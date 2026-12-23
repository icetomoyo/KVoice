# `KVoice-ASR-Nano` 架构设计与 Step 2.1 同题基线实测报告

> 状态：Step 2.1 摸底完成，进入 Step 2.2 裁剪蒸馏实现（2026-12-23）  
> 目标：打造 **纯 `onnxruntime-node`（彻底替代 `sherpa-onnx-node`）、体积比 Cohere 2.0 Nano（494 MB）小 40%–60%、但在中英与中英混说上全面反杀 Cohere** 的 Apache-2.0 合规通用离线 ASR 模型。

---

## 1. Step 2.1 四家同题实测基线（400 条冻结多环境公开盲测集）

评测集位于 `experiments/asr/data/eval_frozen/eval.jsonl`（严格冻结、零入训、公开多说话人/多环境，400 条合计 0.70 小时）：
- `eval_fleurs_zh`（100 条，Google FLEURS 中文普通话，CC-BY-4.0）
- `eval_fleurs_en`（100 条，Google FLEURS 英语，CC-BY-4.0）
- `eval_librispeech_other`（100 条，LibriSpeech `test-other` 噪声/口音英语，CC-BY-4.0）
- `eval_ascend_cs`（100 条，CAiRE/ASCEND 真实对话中英混说，**仅离线评测，严禁训练**）

原始预测与详细 JSON 报告均归档在 `experiments/asr/artifacts/step2_1_baselines/`：

| 模型 | 磁盘体积 / 参数 | 综合 MER | **真实中英混说 (`ASCEND`)** | 中文 (`FLEURS-zh`) | 英文 (`FLEURS-en`) | 噪声英文 (`Libri-other`) | 4 核 CPU 延迟 P50 / P95 (`RTF`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-ASR-0.6B-hf`**（Apache-2.0，教师/底座） | `782.43M`（原版 ONNX ~780–960 MB） | **`5.75%`** 🏆 | **`19.83%`** 🏆 | **`4.25%`** 🏆 | **`5.00%`** 🏆 | **`4.23%`** 🏆 | GPU BF16 基线（待导出后测 CPU） |
| **`cohere-transcribe-2.0-nano-int8`**（KBot 现役精转） | `456M` / **493.95 MB** | `8.24%` | `32.83%` ❌ | `5.63%` | `5.43%` | `7.71%` | `189.1 ms` / `415.1 ms` (`0.035`) |
| **`fun-asr-nano-ctc-int8`**（KBot 现役预览） | **252.22 MB** | `10.92%` | `22.33%` | `7.78%` | `12.87%` | `10.10%` | `72.4 ms` / `135.7 ms` (`0.013`) |
| **`sensevoice-small-int8`** | **226.43 MB** | `21.78%` | `26.00%` | `7.04%` | `29.49%` ❌ | `40.34%` ❌ | `85.2 ms` / `180.9 ms` (`0.015`) |

### 核心基线结论
1. **为什么 `cohere-transcribe-2.0-nano-int8`（494 MB）既大又不够用**：单语还算稳（中文 `5.63%`、英文 `5.43%`），但因其在 KBot 侧被迫锁定 `language: 'zh'` 且本质为 14 语通用底座，一遇到**真实中英混说（`ASCEND`）错误率飙至 `32.83%`**，且 4 核 CPU P95 延迟高达 **`415 ms`**。
2. **为什么选 `Qwen/Qwen3-ASR-0.6B-hf`（Apache-2.0）作为 `KVoice-ASR-Nano` 手术底座**：它在 4 个维度**全线碾压 Cohere 2.0 Nano**——综合 MER 相对下降 **`30.2%`**（`5.75%` vs `8.24%`），真实中英混说直接领先 **`13.0` 个百分点**（`19.83%` vs `32.83%`），噪声英文几乎砍半（`4.23%` vs `7.71%`），且原生自动带标点与中英切换。

---

## 2. `Qwen/Qwen3-ASR-0.6B-hf` 实测参数解剖与瘦身账本

通过 `bench_qwen3_asr.py` 对实际权重张量的逐层统计：

| 模块 | 原版 `Qwen3-ASR-0.6B` | `KVoice-ASR-Nano`（主规格 `18E-6D-16k`） | `KVoice-ASR-Nano-Lite`（备选 `14E-6D-16k`） | 裁剪依据 |
|---|---:|---:|---:|---|
| **Audio Encoder**（`d=896`, 14H, 128-Mel） | `184.65M`（18 层） | **`184.65M`**（保留全 18 层） | `144.8M`（剪至 14 层） | 编码器只占总参数 23.6%，却是跨口音/混说/抗噪的灵魂，主规格优先全留 |
| **Vocab Embedding（tied `lm_head`）** | `155.58M`（151,936 词） | **`16.78M`**（16,384 纯中英词 + 256 byte fallback） | `16.78M`（16,384 词） | 裁掉 89% 非中英语种与冷僻 BPE，立省 **`138.8M`**，Byte 回退保底零 OOV |
| **Qwen3 Text Decoder**（`h=1024`, GQA `16Q/8KV`） | `440.47M`（28 层） | **`94.39M`**（剪至 **6 层**） | `94.39M`（6 层） | 遵循 Distil-Whisper / Cohere 黄金配比（强编码器 + 浅解码器），每 token CPU 解码提速 **`4.7×`** |
| **Norms / Other** | `1.72M` | `1.72M` | `1.72M` | — |
| **总参数量** | `782.43M` | **`297.54M`**（原版 `38%`） | **`257.7M`**（原版 `33%`） | 比 Cohere `456M` 小 **35%–43%** |
| **预估纯 ONNX 体积** | ~780–960 MB | **INT8 `~295 MB`** / **Q4-INT8 `~195 MB`** | **INT8 `~255 MB`** / **Q4-INT8 `~170 MB`** | 相比 Cohere `494 MB` 直降 **40%–65%** |

---

## 3. `KVoice-ASR-Nano` 验收红线（必须硬刚赢过 Cohere 2.0 Nano）

在完全相同的 400 条冻结公开评测集（以及后续扩展的 AISHELL-1 test + 静音幻觉测试）上，**`KVoice-ASR-Nano` 达到以下全部指标方可封版接入 `@kvoice/runtime`**：

1. **综合 MER**：`<= 7.0%`（明确胜出 Cohere `8.24%`）；
2. **真实中英混说 (`ASCEND`)**：`<= 23.0%`（大幅领先 Cohere `32.83%`，逼近原版 `Qwen3-ASR-0.6B` 的 `19.83%`）；
3. **中文 (`FLEURS-zh`) / 英文 (`FLEURS-en` & `Libri-other`)**：中文 `<= 5.0%`、英文 `<= 6.5%`（全面优于或持平 Cohere）；
4. **体积**：ONNX 离线包 **`<= 300 MB`**（目标 `195–295 MB`，显著小于 Cohere `494 MB`）；
5. **纯 CPU 延迟与零 `sherpa-onnx`**：4 核 CPU P50 `<= 180 ms`、P95 `<= 360 ms`，完全运行在纯 `onnxruntime-node`（通过 `@kvoice/runtime` 宿主注入 `ort`，彻底告别 `sherpa-onnx-node`）；
6. **100% 合规洁净室**：训练语料严格通过 `compliance_gate.py --require-snapshots`（`AISHELL-1` Apache-2.0 + `AISHELL-3` Apache-2.0 + `THCHS-30` Apache-2.0 + `Google FLEURS` CC-BY-4.0 + `LibriSpeech` CC-BY-4.0 + 双 Apache-2.0 教师清洗后的 `Common Voice zh-CN` CC0-1.0 + 适度中英混说合成补盲），蒸馏教师为 `Qwen/Qwen3-ASR-0.6B-hf` / `1.7B`（Apache-2.0）。

---

## 4. Step 2.2-v1 实测复盘与 v2（Colab A100）升级方案

### 4.1 v1 首轮快跑复盘（6L 解码器 + 34.3h 未对齐无标点真值）
- **验证通过的部分**：`151k → 16,384` BPE 闭环词表裁剪（零 `<unk>`、零漂移）与共享编码器 BF16 精确 KL 蒸馏完全跑通，3 轮 loss 从 `30.46 → 1.01`，`LibriSpeech test-other` 噪声英文已达 `16.45%` 并能逐词准确转写整句。
- **定位到的两大瓶颈**：
  1. **CE/KL 标点与终止符打架（主因）**：`AISHELL-1` / `LibriSpeech` / `FLEURS transcription` 原真值均无标点，而教师 `Qwen3-ASR-0.6B-hf` 必然预测标点后再结束，导致学生学会输出 `。` 却没学过 `。` 后接 `<|im_end|>`，产生句末 `。。。。` 循环与 `ASCEND` 短句大量插入错误。
  2. **6L 一步裁太深 + 仅 14h 中文**：28→6 层丢掉 79% 解码器容量，中文同音字与短句语种判别承压。

### 4.2 v2 根治方案与 Colab 优先训练流程
> **算力策略**：后续重 GPU 批量打标与蒸馏统一迁移至 **Google Colab（A100 / L4）**（见 [`experiments/asr/colab/kvoice_asr_nano_colab.ipynb`](../../experiments/asr/colab/kvoice_asr_nano_colab.ipynb)），自动挂载 Google Drive 持久化伪标签与检查点，不再占用本地桌面显卡。

1. **教师对齐伪标签（`label_with_teacher.py`）**：在 Colab GPU 上批量用 `Qwen/Qwen3-ASR-0.6B-hf` 生成带标点/大小写/`<|im_end|>` 的 `teacher_raw_target`，按与原真值 `MER <= 12%` 过滤脏句，彻底让硬 CE 与软 KL 100% 同向发力。
2. **主规格升级为 `12L` 解码器（`18L Enc 185M + 12L Dec 189M + 16k Vocab 16.8M = 391.9M`）**：
   - 纯 ONNX 导出采用 **Encoder INT8（~185 MB）+ Decoder INT4（~95 MB）≈ `~280 MB`**，仍比 Cohere 2.0 Nano（`494 MB`）小 **43%**，同时解码器容量翻倍、CPU 逐 token 仍比原版 28L 快 `2.3×`。
3. **扩大合规中文训练池 + 两阶段蒸馏**：
   - 在 Colab 高速云网直接拉取 `AISHELL-1`（60–120 位说话人，Apache-2.0，约 25–55h 中文）+ `Google FLEURS zh/en` + `LibriSpeech`；
   - **Stage 1**（冻结 18L 编码器，4 轮对齐 KL 蒸馏 + 20% 真实 Concat-CS 混说）→ **Stage 2**（解冻全模型联合低学习率微调 2 轮），直奔 `400` 条冻结集 **综合 MER `<= 7.0%`、`ASCEND <= 23.0%`**。
4. **Step 2.3（本地纯 CPU 导出与 `@kvoice/runtime` 集成）**：
   - 从 Google Drive 拉回达标检查点，在本地导出 `audio_encoder.onnx` + `decoder_step.onnx`（KV-Cache），执行选择性 INT8/INT4 量化与 4 核 CPU 延迟验收，最终以 `createAsr()` 插件合入 `packages/kvoice-runtime/`。
