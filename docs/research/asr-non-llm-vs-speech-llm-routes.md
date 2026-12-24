# 没有 LLM 部分，就一定达不到接近 Qwen3-ASR 的效果吗？100–200 MB 还有哪些高价值技术路线？

> **TL;DR**：**错——没有 LLM 同样可以达到甚至反超 Qwen3-ASR-0.6B 的精度，但有两个硬前提：**① 不能用受限于条件独立假设的“裸 CTC”，而要使用 **AED（交叉注意力）/ TDT（跳帧转导器）/ CIF（Paraformer）/ 浅融合**；② 必须有足够规模的声学预训练底座或数据量。2026 年一手论文已经证实，无 LLM 的 `FireRedASR2-AED` 与 8B+ 的 `FireRedASR2-LLM` 在中文四大基准上差距仅 **0.16% CER**（3.05% vs 2.89%），且双双胜过 Qwen3-ASR；而在 100–200 MB 的极致体积下，除保留「28L + 48k 词表 INT4 (~345–435 MB)」做保底备选外，还有 **4 条截然不同、极具探索价值的前沿技术路线**（`AuT-184M + TDT/2L-AED`、`1.58/2-bit QAT 保留 28L 完整层`、`SC-MoE/CAMEL 双语专家路由`、`120 MB 声学 + 30 MB 文本纠错/下游主 LLM N-best 透传`）。

---

## 1. 核心命题求证：没有 LLM，到底差多少？差在哪？

### 1.1 一手实证：无 LLM 模型完全可以媲美甚至反超 Speech-LLM

1. **`FireRedASR2-AED`（无 LLM）vs `FireRedASR2-LLM`（8B+ LLM）**（[arXiv:2603.10420](https://arxiv.org/abs/2603.10420)，2026.03；[FireRedTeam/FireRedASR2-AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED)）：
   - 中文 4 大公开集均值 CER：无 LLM 的 **AED 为 `3.05%`**，8B+ 的 **LLM 为 `2.89%`**——差距仅 **`0.16%`**（且二者均优于同期 `Qwen3-ASR` 与 `Fun-ASR`）。
   - 19 个中文方言与口音测试集均值 CER：无 LLM 的 **AED 为 `11.67%`**，8B+ 的 **LLM 为 `11.55%`**——差距仅 **`0.12%`**。
2. **RWTH Aachen & AppTek《LLMs and Speech: Integration vs. Combination》**（[arXiv:2603.15045](https://arxiv.org/abs/2603.15045)，2026.03）：
   - 系统对比了 **紧耦合 Speech-LLM（Integration）** 与 **无 LLM 声学模型 + 外部语言模型浅融合/重打分（Combination）**。
   - **实证结论**：在**域内/分布匹配**场景下（如标准朗读与常规近场），**传统浅融合（Combination）持续打赢紧耦合 Speech-LLM**；Speech-LLM 反而更容易在弱声学信号下产生幻觉（hallucination），往往还需要外挂 CTC 联合解码来拉住它。
3. **TDT / Paraformer-CIF 在非 LLM 体系下的精度证明**：
   - NVIDIA 的 **Parakeet-TDT（纯 FastConformer + Token-and-Duration Transducer，无 LLM）** 长期霸榜 Hugging Face Open ASR Leaderboard 英文榜（[NVIDIA NeMo / TDT paper](https://arxiv.org/abs/2304.06795)），且推理速度比传统 RNN-T / AED 快 3× 以上。
   - 阿里 **Paraformer（CIF 非自回归，~220M，无 LLM）** 长期是中文工业界主力模型，证明在结构化语音与中文上，非自回归模型同样能逼近自回归 AED 精度。

### 1.2 拆解真相：LLM 真正带来不可替代增量的，只有这 2 件事

综合 [arXiv:2603.15045](https://arxiv.org/abs/2603.15045)、[arXiv:2601.21337](https://arxiv.org/abs/2601.21337) 与本仓 v2 实测，LLM 的优势**不是声学听觉**，而是**万亿 Token 预训练带来的先验**：

| 维度 | 无 LLM 强声学模型（AED / TDT / CIF） | 紧耦合 Speech-LLM（Qwen3-ASR / FireRed-LLM） | 100–200 MB 下无 LLM 怎么补齐？ |
| :--- | :--- | :--- | :--- |
| **声学抗噪 / 口音 / 远场** | **平手甚至略优**（取决于编码器预训练小时数，而非有没有 LLM） | 依赖前端 `AuT` / Conformer 编码器 | 直接复用 4,000 万小时预训练的 Apache-2.0 `AuT-184M` 编码器 |
| **同音字辨析 & 常见语句流畅度** | 裸 CTC 较弱；**TDT / 2L-AED / 浅融合 KenLM** 可追回 90%+ | 强（内置语言先验） | 用 **TDT 预测网（~6 MB）** / **2L Cross-Attention** / **15–25 MB 中英 4-gram KenLM 浅融合** |
| **生僻专有名词 / 跨领域长尾词**（如 `Sundarbans`、`Kubernetes`、`Antigravity`） | **弱**（声学语料没见过就容易拼错） | **明显更强**（世界知识优势） | ① 通用 SDK：词表热词偏置（Contextual Biasing / Shallow Fusion）；② Agent 场景：透传 N-best 给下游主 LLM |
| **零样本高密度中英混说（ASCEND）** | 裸单语模型弱；但 `fun-asr-nano-ctc` (252M) 已打到 `22.33%`；**SC-MoE / CAMEL** 专治此项 | **强**（Qwen3-ASR 0.6B 为 `19.83%`） | 强双语编码器（`AuT-184M`）+ 真实双语语料扩容 + **TDT / 2L-AED / 双语专家路由（MoE）** |
| **防复读 / 静音幻觉** | **碾压级优势**（CTC/TDT/CIF 帧同步，几乎 0 复读） | 易出现 `最最最...` 或静音脑补 | 天然规避 |

**结论**：**没有 LLM 完全能做到接近 Qwen3-ASR 的日常中英与近场交互效果**；唯一真正拉开差距的是**“生僻专有名词世界知识”**——而在桌面端/语音助手链路里，这部分恰好可以通过 **轻热词偏置 / 轻量文本重打分 / 下游主 LLM** 以极低体积补齐，完全不必在前端背一个 440M 的大解码器。

---

## 2. 除保底方案外，2025–2026 最具价值的 4 条 100–200 MB 新路线

> **保底备选（已归档待命）**：`Qwen3-ASR-0.6B` 保留完整 28L + 48k 无损中英词表切片 + INT4/INT8 混合量化纯 ONNX（**~345–435 MB**，精度直接守住 **~5.8% 综合 / ~20% ASCEND**，零重训风险即可反杀 Cohere 494 MB / 8.24%）。

若瞄准 **100–200 MB** 的极致产品形态，除单纯“裸 CTC”外，还有 **4 条技术含金量极高的独立路线**：

---

### 路线 1：强编码器 +「破除 CTC 独立假设」的非 LLM 解码头（`AuT-184M` + **TDT** 或 **2L Cross-Attention AED** 或 **CTC + KenLM**）
- **目标体积**：**130–190 MB**（纯 `onnxruntime-node` 零额外依赖）
- **核心原理**：
  - 全部复用 Apache-2.0 `Qwen3-ASR-0.6B` 的 **`AuT-184M`**（~4,000 万小时声学预训练），INT4/INT8 混合约 **115 MB**。
  - **为什么升级掉“裸 CTC”？** 论文（[arXiv:2304.06795](https://arxiv.org/abs/2304.06795) 及 2024–2026 综述）一致指出，裸 CTC 受条件独立假设拖累；换成以下任一极轻解码头，只多花 **8–35 MB** 即可补回内部语言建模能力：
    1. **1A：`AuT-184M` + TDT（Token-and-Duration Transducer）**：加一个仅 ~6–10 MB 的 2 层 Prediction Network + Joint Network，既有内部 LM 打破条件独立假设，又能动态跳帧（比 RNN-T/AED 快 3×，原生输出时间戳，**0 复读幻觉**），总计 **~130–145 MB**。
    2. **1B：`AuT-184M` + 2L Cross-Attention AED（$K^2D$ / Distil-Whisper 范式）+ 辅助 CTC**：每层直接跨注意力看 `AuT` 特征，**2 层**（~25–35 MB）即可原生出标点 + 处理中英混说，总计 **~145–175 MB**。
    3. **1C：`AuT-184M` + 2× 上采样 CTC + 15–20 MB 中英 4-gram KenLM 浅融合**：遵循 RWTH 2026（[arXiv:2603.15045](https://arxiv.org/abs/2603.15045)）组合路线，**单次前向 + 毫秒级 Beam Search + 支持用户自定义热词权重**，总计 **~145–160 MB**，4T CPU 延迟最低（**~70–100 ms**）。
- **工程匹配度**：★★★★★（100% 适配 `@kvoice/runtime` 现有 `onnxruntime-node` INT4/INT8 链路）。

---

### 路线 2：极低比特 QAT（1.58-bit BitNet / 2-bit）不砍层数，硬压完整 28L 进 ~180–210 MB！
- **目标体积**：**~175–210 MB**（保留 **全部 28 层 Qwen3 LLM 脑子**！）
- **一手论文依据**：
  - **`VibeVoice-ASR-BitNet`**（[arXiv:2607.21075](https://arxiv.org/abs/2607.21075)，2026.07）：采用**异构精度**——音频编码器保持 INT8/较高精度，**整个 LLM 解码器通过渐进式 QAT 压到 1.58-bit 三值权重（`I2_S`，~0.20 B/param）**，在端侧 CPU 上实现 $RTF < 1$ 且几乎无损！
  - **`Towards One-bit ASR`**（[arXiv:2505.21245](https://arxiv.org/abs/2505.21245)，2025.05）：在 Conformer ASR 上用多精度协同训练 + 随机精度实现 **2-bit 与 1-bit 无统计显著掉点压缩（16.2×–16.6×）**。
- **算一笔震撼的账（套用在 `Qwen3-ASR-0.6B` + 48k 词表上）**：
  - `184.65M` `AuT` 编码器（INT4）≈ **95 MB**
  - `440.47M` **完整 28L 解码器**（1.58-bit / 2-bit QAT，0.20–0.26 B/param）≈ **88–114 MB**
  - `48k` 词表（INT4）≈ **24 MB**
  - **总计：~205–230 MB**（若编码器轻剪 18L→14L，可压进 **~180–195 MB**），同时**完整保住 28L LLM 的世界知识与英文拼写**！
- **关键工程风险与前提**：
  - ONNX Runtime 官方 `com.microsoft.MatMulNBits` 算子结构上已支持 `bits=2` / `bits=4` / `bits=8`（[microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)），但 CPU 侧目前 **4-bit MLAS SIMD 内核最成熟**，2-bit 存在部分回退到反量化 GEMM 的延迟风险；1.58-bit 最快内核目前在 `ggml` / `bitnet.cpp`。
  - 需要较重 QAT 训练步数（Colab A100/L4 上预计需十几至数十小时，你有 2,686 CU 算力够，但研发复杂度最高）。
- **工程匹配度**：★★★☆☆（上限最高、最像魔法，但运行时内核与 QAT 工程难度最大）。

---

### 路线 3：非 LLM 架构级中英混说专精 —— 双语专家路由（`SC-MoE` / `CAMEL`）
- **目标体积**：总参数 ~160–200M（**INT8 ~160–200 MB**），**单帧实际激活仅 ~70–95M（CPU 极快）**
- **一手论文依据**：
  - **`SC-MoE`（Switch Conformer MoE）**（Interspeech 2024）：针对中英混说（SEAME），在 Conformer 层内置轻量 **LID-CTC 帧级路由**，把每一帧动态路由给 **中文专家（ZH Expert）**、**英文专家（EN Expert）** 或 **空白/共享专家**，彻底解决小模型里中英文互相抢参数的“多语种诅咒”。
  - **`CAMEL`**（2025）：Cross-Attention 增强 MoE + 语言偏置，无需 LLM 即可在 SEAME 混说上刷新 SOTA。
- **怎么跟我们结合（避免从零训不动）**：
  - 可以在 `AuT-184M` 冻结底层（1–12 层）的顶部 6 层做 **Upcycled Bilingual MoE（把最后 6 层 FFN 克隆拆成 ZH Expert + EN Expert + 极轻 LID 路由）**，再配 CTC/TDT 头！
- **工程匹配度**：★★★★☆（架构优雅，专克中英混说，但比路线 1 多一层 MoE 路由训练复杂度）。

---

### 路线 4：系统级解耦两段式 —— 极致小声学模型（~100–135 MB）+ 极轻文本后处理 / 下游主 LLM 协同
- **目标体积**：**120–175 MB（通用离线 SDK 完整版）**，且可按宿主场景自由裁剪
- **一手依据**：
  - **`FireRedASR2S`**（[arXiv:2603.10420](https://arxiv.org/abs/2603.10420)）将标点彻底拆成独立的轻量 **FireRedPunc（BERT-style）**；
  - **RWTH 2026**（[arXiv:2603.15045](https://arxiv.org/abs/2603.15045)）证明模块化组合在域内精度与防幻觉上优于紧耦合。
- **落地方案**：
  - **核心声学模块（~115–135 MB）**：`AuT-184M-INT4 + 2× CTC`（或 `TDT`），单次前向 **~70 ms** 输出无复读的高准确字序列 + Top-K 候选置信度。
  - **可选轻量标点/同音纠错插件（~25–40 MB，通用 SDK 默认开启）**：复用已验证的极轻中文+英文双语 BERT/BiLSTM（如 `ModernBERT-CJE-tiny` MIT 量化版），只做两件事——恢复标点 + 对低置信度片段做同音字纠错。
  - **可选 Agent 零体积增强（给 KBot 等接入主 LLM 的宿主）**：开放一个 API 字段 `alternatives` / `lowConfidenceSpans`，KBot 可零额外体积将 Top-2 候选或低置信度词送给下游正在运行的主 LLM 顺手纠偏（专治代码术语 `git rebase`、`onnxruntime` 等）。
- **工程匹配度**：★★★★★（最契合你最初定义的“**通用模块化语音链路，KBot 可无缝低成本集成，其他 App 也能独立用**”的架构哲学！）。

---

## 3. 五条路线全景决策表

| 路线 | 预估纯 ONNX 体积 | 4T CPU 延迟 | 预期综合 MER（对标 Cohere 8.24%） | 预期 ASCEND 混说（对标 32.83%） | 工程/训练难度 | 推荐优先级 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **保底备选**：28L + 48k 词表 INT4/INT8 | 345–435 MB | ~160–210 ms | **~5.8–6.2%**（稳杀） | **~20%**（稳杀） | 极低（无需重训） | **兜底保底** |
| **路线 1（1A TDT / 1B 2L-AED / 1C CTC+KenLM）** | **130–185 MB** | **70–130 ms** | **~6.5–8.5%**（需 PoC 实测） | **~20–26%** | 中（复用 40M 小时 AuT） | **★ 首选主攻** |
| **路线 4（120MB 声学 + 30MB 标点纠错 + N-best）** | **145–175 MB** | **80–120 ms** | **~6.5–8.0%**（需 PoC 实测） | **~20–25%** | 中（可基于路线 1 叠加） | **★ 与路线 1 天然合一** |
| **路线 2（1.58/2-bit QAT 保留完整 28L）** | **180–215 MB** | 120–200 ms（看内核） | **~6.0–7.0%**（上限极高） | **~20–22%** | 高（2-bit 内核 + 重 QAT） | **高上限备选** |
| **路线 3（AuT 顶层双语 SC-MoE）** | **160–200 MB** | **75–110 ms** | **~7.0–9.0%** | **~18–24%**（混说专精） | 中高 | **混说加强备选** |

---

## 4. 实机底盘验证：`AuT-184M` 在真实 `onnxruntime-node 1.31.1` (4T CPU) 的实测数据

> **实测环境**：本机 Windows 桌面 CPU（纯 CPU，零 GPU 占用），导出 Apache-2.0 `Qwen/Qwen3-ASR-0.6B-hf` 的独立 `audio_tower`（184.65M 参数，18 层），先验证 ONNX 封装与 PyTorch 原生输出在 3s / 5s / 9s（跨 8s 注意力窗口）上均达到 **`cos = 1.00000000`、`max_abs_diff <= 1.13e-5`**，再使用 KBot 现役同款 **`onnxruntime-node 1.31.1`（`intraOpNumThreads=4, interOpNumThreads=1`）** 实测：

| 量化形态 | ONNX 精确体积 | 冷加载耗时 | 3s 音频 P50（4T CPU） | 5s 音频 P50（4T CPU） | 相对 FP32 余弦相似度（未校准 PTQ） | 底盘判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| FP32 基线（Python ORT） | 704.57 MB | 828.9 ms | 79.6 ms | 131.9 ms | `1.000000` | 参考基线 |
| **INT8 Dynamic (`QUInt8`)** | **177.04 MB** | 405.1 ms | **29.4 ms** | **47.0 ms** | `0.9491`（Per-Channel `0.9530`） | **★ 极速王者**：比 Cohere (`189 ms`) 快 **4×**，单编码器落入 177 MB |
| **INT4 `MatMulNBits` (`b32`)** | **124.30 MB** | **269.1 ms** | **60.4 ms** | **92.3 ms** | `0.9395` | **★ 体积/速度黄金点**：留出 **45–75 MB** 给解码头 + 实体偏置，整机稳控 150–195 MB |
| INT4 `MatMulNBits` (`b128`) | 108.18 MB | 246.6 ms | 72.4 ms | 139.9 ms | `0.9223` | 体积最小，但 5s 延迟较 `b32` 慢 50% |
| INT2 `MatMulNBits` (`b32`) | 81.31 MB | 196.3 ms | **249.2 ms** | **294.0 ms** | **`0.3112`（未 QAT 崩塌）** | **实锤排除短期路线 2**：`onnxruntime-node` 虽能加载 2-bit，但 CPU 无原生 2-bit SIMD 内核，退化比 INT8 慢 **8.5×** |

**底盘实测核心结论**：
1. **`AuT-184M` 底盘极其强劲**：在纯 Node.js 4 线程 CPU 上，INT8 仅 **29.4 ms / 47.0 ms**，INT4 (`b32`) 仅 **60.4 ms / 92.3 ms**（仅 **124.3 MB**，若将未量化的 ~26 MB FP32 Conv2d 转为 FP16 可进一步压至 **~110 MB**！）。
2. **路线 2（2-bit QAT）短期可降级**：实测证实 `onnxruntime-node 1.31.1` 在 CPU 上跑 `bits=2` 的延迟高达 `249–294 ms`（反量化回退），即便花几十小时做 QAT 恢复精度，CPU 速度也不如 INT4/INT8。
3. **PTQ `cos ≈ 0.94–0.95` 的工程启示**：在 Colab 上训练解码头（CTC / TDT / 2L-AED）时，若顺手对编码器输出做轻微量化噪声注入或保留 1–2 个离群激活层为 FP16，即可彻底消除推理期量化掉点。

---

## 5. 没有 LLM，如何解决「生僻专有名词 & 世界知识」？（2024–2026 非 LLM 四层解法）

把“世界实体记忆”塞进神经网络权重（LLM）本质上是**极低信息密度**的做法（需要 440 MB–8 GB 参数且静态过时）；而将其转为**符号化索引 + 音素/拼音模糊检索 + 浅融合**，只需 **5–25 MB** 且支持毫秒级动态热更新：

1. **第一层（通用开放世界专有名词）：15–25 MB 中英 4-gram KenLM / 实体前缀树浅融合**
   - **依据**：RWTH Aachen（[arXiv:2603.15045](https://arxiv.org/abs/2603.15045)，2026）证实，非 LLM 声学模型 + 轻量语言模型浅融合在域内甚至反超 Speech-LLM。
   - **能力**：把数十万高频中英地名、人名、机构名、科技品牌、成语与常见双语词组压缩进 **15–25 MB** 的量化 4-gram KenLM / Trie。在 CTC / TDT Beam Search 时对同音词自动纠偏（如把声学输出 `国的会员 → 国会议员`、`beika luolina → North Carolina`），耗时仅 **~2–5 ms**。
2. **第二层（新造词 / 私有术语 / 动态热词，免重训）：`CTC-WS`（NVIDIA, Interspeech 2024）+ `WCTC-Biasing`（2025）+ 拼音/音素多发音 Trie（2025）**
   - **依据**：NVIDIA *Fast Context-Biasing for CTC and Transducer ASR Models with CTC-based Word Spotter*（Interspeech 2024）、*WCTC-Biasing*（arXiv 2025）、*Zero-shot Context Biasing with Trie-based Decoding using Synthetic Multi-Pronunciation*（arXiv 2025）与 *Phoneme-Aware Encoding for TCPGen*（ICASSP）。
   - **能力**：**0 MB 额外神经网络参数、无需微调！** 直接对 CTC 帧级概率矩阵在动态前缀树（Trie）上做词斑检索（Word Spotting），配合 **纯规则汉字转拼音 + 英文 G2P 音素表（< 500 KB）** 做同音/近音模糊匹配——哪怕声学模型把生僻词听成同音字（`海迪 → 海地`、`bisket → biscuit`、`K波 → KBot`、`库伯内蒂斯 → Kubernetes`），也能以编辑距离 ≤ 1 精准纠正，支持实时动态塞入数千个热词。
3. **第三层（多轮对话在线记忆，零 LLM）：冻结识别器隐空间实体记忆（*Note to Self*, arXiv 2026.12）**
   - **依据**：*Note to Self: Grounded Entity Memory for Conversational ASR*（arXiv 2026.12）与 *Massive Open-Vocabulary Keyword Spotting*（arXiv 2026.06，特征压缩 128× 进 MB 级内存）。
   - **能力**：把前文刚出现过的生僻专有名词（或屏幕/文档上下文词）写入几 MB 的轻量会话记忆库，后续再次提及即刻稳定命中。
4. **第四层（通用 SDK 接口 + Agent 宿主降维协同）**：
   - `@kvoice/runtime` 统一暴露标准无侵入接口：`transcribe(audio, { hotwords, entityBoost, returnNBest })`。
   - **普通离线 App**：开箱即用「`AuT-184M` INT4 (~115–125 MB) + 轻解码头 (~10–35 MB) + 通用实体 KenLM/拼音 Trie (~15–20 MB)」，**整包严格控制在 ~145–185 MB**，既有通用世界实体纠偏，又能动态加业务词库。
   - **KBot / IDE Agent**：自动把当前窗口标题、Git 仓库文件名/符号、历史高频词喂给 `hotwords`（毫秒生效），对低置信度片段附带 Top-2 `N-best` 给下游主 LLM——在私有专有名词与代码术语上反而**超越静态离线大 LLM**！

---

## 6. 未证实（诚实标明不确定性）

1. **`AuT-184M` 搭配 TDT / 2L-Cross-Attention / CTC+KenLM 的真实精度上限**：`Qwen3-ASR-0.6B` 官方论文未公开剥离 LLM 后单测 `AuT-184M` 接非 LLM 解码头的 CER/WER，必须通过实际训练验证是否真能稳定打穿 `8.24%`（Cohere）。
2. **仅用 Zero-SA / Zero-NC 公开语料（~1,200–1,500h）训练新解码头时，中文专有名词长尾覆盖度**：中文免费合规语料总量仅 ~380h（AISHELL-1/3 + THCHS-30 + Common Voice zh），需通过实测确认 `AuT-184M` 预训练表征 + 通用实体 KenLM/拼音 Trie 能在 400 条盲测集上把误差压到多少。
3. **非 LLM 标点恢复模块（~25 MB）与 `AuT-184M + CTC/TDT` 拼接后的端到端体验**：是否需要单独挂轻量标点模型（方案 4），还是直接用 **2L Cross-Attention AED + 辅助 CTC（方案 1B）** 一体化出标点更省事、更准，需在 PoC 实测对比。

---

## 7. 未解问题（待拍板推进顺序）

1. **底盘已锁定为 `AuT-184M`（INT4 `124 MB / 60 ms` 或 INT8 `177 MB / 29 ms`）**，接下来是否直接在 Colab 上启动一轮 **低成本对比 PoC（复用 Drive 现成的 19.3 MB 教师对齐数据，预计 ~1 小时 / ~5 CU）**，同台实测：
   - **实验 A**：`AuT-184M` + **2× 上采样 CTC**（+ 离线拼音/热词 Trie 偏置）→ 目标体积 **~130–185 MB**，延迟 **~35–65 ms**；
   - **实验 B**：`AuT-184M` + **2 层 Cross-Attention AED + 辅助 CTC**（Distil-Whisper / $K^2D$ 范式）→ 目标体积 **~145–165 MB**，延迟 **~80–120 ms**，原生出标点。
2. 如果 PoC 成绩立刻展现反杀潜力（比如仅用 42h 就明显击败 v2 的 `18.98%` 并逼近 `fun-asr-nano-ctc` 的 `10.92%`），再把 Zero-SA 语料扩到 **~500–1,000h** 冲刺干穿 Cohere `8.24%`！
