# 100–200 MB 体积内能否做出商用合规、纯 CPU、在中英+混说上反杀 Cohere 2.0 Nano (494 MB / 8.24% MER) 的 ASR 模型？

> **TL;DR**：**能，但必须彻底抛弃“裁剪大 LLM 解码器”路线，转向“超强预训练语音编码器 + 极轻解码头（CTC / 2L Cross-Attention AED）”架构。** 参数量物理规律决定了 100–200 MB 预算（INT8 ≤ 190M、INT4 ≤ 360M）装不下 28L/12L LLM 解码器；而 Apache-2.0 的 `Qwen3-ASR-0.6B` 内部自带一块 **仅 184.65M 参数、经 ~4,000 万小时多语种音频预训练的 `AuT` 编码器**（INT4/INT8 混合仅 ~115–135 MB，纯 INT8 185 MB）。在其上挂载 **2× 上采样 CTC 头**（或 **CTC + 2 层交叉注意力浅解码器**，参考 Distil-Whisper / K²D / U2-Whisper 范式），配合扩大 Zero-SA 公开语料至 1,000–1,500h 与教师伪标蒸馏，是 2026 年在 **125–185 MB** 体积内冲击 **< 8.0% MER / < 25% ASCEND / < 100 ms 4T CPU** 的最高胜率路径。

---

## 1. 参数量与体积的物理硬边界

要落在 **100–200 MB** 的 ONNX 交付体积内，总参数量存在不可绕过的物理上限：

- **纯 INT8（~1.0 B/param）**：总参数必须 **≤ 190M**。
- **INT4/INT8 混合量化（线性层 Q4 ~0.52 B/param，Conv/Norm/Head INT8）**：总参数必须 **≤ 280–330M**。
- **反证（本仓 v2 实测）**：`KVoice-ASR-Nano v2` 将 `Qwen/Qwen3-ASR-0.6B-hf` 的 28L Decoder-Only LLM 硬砍至 12L（仍占 391.93M / ~280 MB），在 ~42h 语料上仅达到 `18.98%` 综合 MER（见本地实测报告 [report.json](file:///c:/Works/GitProj/KodaX-AI/KVoice/experiments/asr/artifacts/nano_12L_v2_400/report.json)）。根因在于 Decoder-Only LLM 缺乏跨层交叉注意力，砍掉 57% 层数后直接破坏其预训练残差流与英文拼写先验，且即便砍一半仍超出 200 MB 红线。

---

## 2. 2025–2026 公开开源生态横向核查（Primary Sources）

以下逐项核对主流开源中英/多语种 ASR 底座的真实参数、体积、协议与中英表现，排除不可行路径：

| 候选底座 | 架构与参数量 | 量化后估算体积 | 权重许可协议 | 中英 / 混说实测或官方基准 | 结论（能否直接作为 100–200 MB 底座） |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`Qwen3-ASR-0.6B` 的 `AuT` 编码器（单拆）** | 18L AuT Encoder，**184.65M**，`d=896`，12.5 Hz (80ms) 帧率，预训练于 **~4,000 万小时**音频（[arXiv:2601.21337](https://arxiv.org/abs/2601.21337)；本地参数统计 [report.json](file:///c:/Works/GitProj/KodaX-AI/KVoice/experiments/asr/artifacts/nano_12L_v2_400/report.json)） | **INT4/INT8 ~115–135 MB**；纯 INT8 185 MB | **Apache-2.0**（[QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)） | 完整 0.6B 模型在本仓 400 条盲测集实测 **5.75% 综合 / 19.83% ASCEND / 4.25% FLEURS-zh / 4.23% Libri-other** | **最强候选底座**：40M 小时声学表征全压在这 184M 里，换掉 440M LLM 解码器即可落入 125–185 MB |
| **`Fun-ASR-Nano-2512`** | `SenseVoiceEncoderSmall` + Adapter + `Qwen3-0.6B`，总计 **~800M**（[FunAudioLLM/Fun-ASR-Nano-2512-hf](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf)） | 完整版 > 450 MB；其 CTC 导出变体本仓实测 **252 MB (INT8)** | **Apache-2.0**（[FunAudioLLM/Fun-ASR](https://github.com/FunAudioLLM/Fun-ASR)） | 本仓实测 `fun-asr-nano-ctc-int8` (252 MB)：**10.92% 综合 / 22.33% ASCEND**（混说已赢 Cohere 32.83%！），4T CPU **72 ms** | **重要实证**：证明“纯 Encoder + CTC（零 LLM 解码器）”在 ~250 MB INT8 / ~150 MB INT4 下就能把 ASCEND 打到 22.3%，仅英文端（12.87% FLEURS-en）稍弱 |
| **`SenseVoice-Small`** | SAN-M 非自回归 Encoder + CTC，~234M（[FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)） | **226 MB (INT8)** | 代码 MIT；**权重为自定义 `MODEL_LICENSE`**（非标准 Apache-2.0/MIT） | 本仓 400 条盲测实测：**21.78% 综合**（FLEURS-zh 7.04%，但 FLEURS-en 29.49%、Libri-other 40.34%） | **淘汰**：英文断崖崩塌 + 权重非标准 OSI 协议 |
| **`Whisper-small` / `medium` / `large-v3-turbo`** | `small` 244M (12E+12D)；`medium` 769M (24E+24D)；`turbo` 809M (32E+4D)（[openai/whisper](https://github.com/openai/whisper)） | `small` INT8 ~244 MB（剪至 2L Dec ~132 MB）；`turbo` INT4 > 420 MB | **MIT** | 即便完整 `whisper-large-v3-turbo` (809M)，公开 FLEURS-zh CER 仍在 **~11.5%–12%**，`whisper-small` 在 **12%–15%+** | **淘汰**：Whisper 原生分词与声调建模对中文天花板不足，难以反杀 Cohere 的 FLEURS-zh 5.63% |
| **`DataoceanAI/Dolphin`** | E-Branchformer + Transformer 联合 CTC-AED：`dolphin-base` **140M**，`dolphin-small` **372.3M**（[arXiv:2503.20212](https://arxiv.org/abs/2503.20212)；[DataoceanAI/Dolphin](https://github.com/DataoceanAI/Dolphin)） | `base` INT8 ~140 MB；`small` INT4 ~195 MB | **Apache-2.0** | 覆盖 40 种东方语言与 22 种中文方言；官方 40 语种均 WER `base 33.3% / small 25.2%`，**侧重东方语种而非强英文** | **次选（偏中文方言）**：英文与中英混说并非其主战场 |
| **`Moonshine` (Useful Sensors)** | 轻量流式/非流式 AED：`tiny-zh` **~27M–34M**，小流式 ~123M（[moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine)） | 35–130 MB | 新版流式与英文版 **MIT**；旧版非英文权重曾使用非商 Moonshine Community License | **单语种专用模型**（`moonshine-tiny-zh` 仅中文），不支持统一中英混说 | **不适用**：单语种架构无法原生处理中英混说 |
| **`FireRedASR2-AED`** | Conformer + Transformer AED，**~1.1B**（[FireRedTeam/FireRedASR2S](https://github.com/FireRedTeam/FireRedASR2S)；[FireRedTeam/FireRedASR2-AED](https://huggingface.co/FireRedTeam/FireRedASR2-AED)） | INT4 仍 > 550 MB | **Apache-2.0** | 中文 4 集均 CER **3.05%**（AISHELL-1 0.57%），中英与方言极强 | **顶级教师模型，但本体太大**：适合做双教师伪标/蒸馏，不适合直接量化到 200 MB 内 |
| **`NVIDIA Parakeet-CTC-0.6B zh-en`** | FastConformer-CTC，**~600M**，17,000h 中英训练（NVIDIA NGC / NeMo） | INT8 ~600 MB，INT4 ~310 MB | **NVIDIA Community Models License**（非 Apache-2.0 / CC-BY-4.0） | FLEURS 中文均值 CER ~10.4%–10.5% | **淘汰**：体积 > 300 MB、协议非标准 OSI、中文 CER 未胜过 Cohere |
| **`k2-fsa / sherpa-onnx` Zipformer 中英双语** | 流式/非流式 Zipformer Transducer/CTC（[k2-fsa/icefall](https://github.com/k2-fsa/icefall)） | INT8 ~150–200 MB | 框架与导出 **Apache-2.0** | 社区权重多含 WenetSpeech 训练来源 | **架构极佳，但上游权重有合规溯源风险**：适合作为从零蒸馏的洁净室学生架构备选 |

---

## 3. 2024–2026 前沿论文给出的破局范式

结合 2024–2026 年 arXiv 语音压缩与蒸馏文献，有三条已被验证有效的技术路径可以直接把精度拉回 100–200 MB 区间：

1. **Distil-Whisper / $K^2D$ 浅层交叉注意力解码器范式（`Full/Strong Encoder + 2-Layer Cross-Attention Decoder`）**：
   - *Distil-Whisper* 与 *Leave No Knowledge Behind ($K^2D$, [arXiv:2407.10603](https://arxiv.org/abs/2407.10603))* 证明：在编码器足够强的前提下，**带 Cross-Attention 的解码器只需要 2 层**（~20–35M 参数）即可在中文-英文 Code-Switching（含 **ASCEND** 基准）上维持接近完整教师的 MER，同时推理提速 5–6×。
   - **关键对比**：我们 v2 之所以 12 层都掉点严重，是因为 `Qwen3-ASR` 的文本侧是 **Decoder-Only（无 Cross-Attention）**，必须靠 28 层深层自注意力既“听音频”又“做语言模型”；而 **Cross-Attention 2L 解码器** 每一层都直接对音频编码器做 `CrossAttn(Q=text, K/V=audio)`，参数效率高出一个数量级。
2. **Speech-LLM 知识蒸馏到纯 Encoder-CTC / 混合 CTC-AED**：
   - *Boosting CTC-Based ASR Using LLM-Based Intermediate Loss Regularization*（arXiv 2025.06）与 *U2-Whisper*（ISCA/arXiv 2025）表明：在预训练强编码器上外挂 **CTC 头**（必要时配 2× 上采样将 12.5 Hz 升至 25 Hz 以消除中文叠字/快速英文的帧率瓶颈），训练期引入教师 LLM 软标签或中间层对齐，推理期完全**非自回归单次前向**，可同时兼顾 < 100 ms CPU 延迟与零复读幻觉。
   - *LLMs and Speech: Integration vs. Combination*（RWTH Aachen，arXiv 2026.07）进一步量化证明：在紧凑端侧算力预算下，**强声学编码器 CTC + 轻量外部语言模型浅融合（如 15–25 MB 中英 4-gram KenLM / 极小神经重打分）**在域内与近场交互中对重型集成 Speech-LLM 极具竞争力。
3. **合规 Zero-SA / Zero-NC 数据扩容（从 42h → 1,200–1,800h）**：
   - 我们 v2 仅使用了 ~42h 音频（且英文仅 ~12h），导致新训练的解码层对英文拼写严重欠拟合。
   - 严格保持 `DATA_POLICY.md` 的 Zero-SA / Zero-NC 红线，免费公开真实语料实际可扩至 **~1,400–2,000 小时**：
     - **中文（~380h）**：`AISHELL-1` 全量 178h（Apache-2.0，OpenSLR 33）+ `AISHELL-3` 85h（Apache-2.0，OpenSLR 93）+ `THCHS-30` 30h（Apache-2.0，OpenSLR 18）+ `Mozilla Common Voice zh` ~80–120h（CC0-1.0，用 Qwen3-ASR + FireRedASR2 双教师一致性过滤清洗）+ `FLEURS zh` ~10h（CC-BY-4.0）。
     - **英文（~1,000–1,500h）**：`LibriSpeech` 全量 960h（CC-BY-4.0，OpenSLR 12）+ `LibriHeavy` 抽样 500h（Apache-2.0，含标点与大小写）+ `FLEURS en` ~10h（CC-BY-4.0）。

---

## 4. 面向 KVoice（100–200 MB）的 3 套可执行技术方案排序

### 方案 A（首选推荐，最高天花板）：`KVoice-ASR-AuT-Hybrid`（184M AuT 编码器 + 2× 上采样 CTC + 可选 2L Cross-Attention 解码器）
- **底座**：直接抽取 Apache-2.0 `Qwen/Qwen3-ASR-0.6B-hf` 的 **`audio_tower`（184.65M，4,000 万小时预训练）**，彻底丢弃 440M 28L Qwen3 LLM。
- **两种子形态（均严格在 125–190 MB 内）**：
  - **A1（极致速度，纯非自回归）**：`AuT-184M`（INT4/INT8 混合 ~115 MB 或纯 INT8 185 MB）+ **2× ConvTranspose 上采样（12.5 Hz → 25 Hz，~2M）** + **8,192 中英字/BPE CTC 头（~8M）**。
    - **体积**：**~125 MB（混合量化）** / **~195 MB（纯 INT8）**。
    - **4T CPU 延迟**：单次前向 **~60–90 ms**（比 Cohere 189 ms 快 2–3 倍），**天生 0 复读幻觉**。
    - **可选外挂**：搭配 ~15–20 MB 中英 KenLM 浅融合纠错，总计仍 **~145 MB**。
  - **A2（极致精度，原生标点 + 混说最强）**：`AuT-184M`（INT4 ~105 MB）+ **2 层 Cross-Attention Transformer 解码器（`d=768`，24k 无损中英词表，~35M → INT8 ~35 MB / INT4 ~20 MB）** + 辅助 CTC 头（训练期联合收敛 + 推理期可做长度/防复读约束）。
    - **体积**：**~145–165 MB**（比 Cohere 494 MB 小 **68%**！）。
    - **4T CPU 延迟**：**~100–140 ms**（2 层解码器每步极轻）。
- **为什么值得先做一个 45 分钟低成本 PoC**：
  - Google Drive 里已经现成存好了 **19.3 MB（~28,000 条）教师对齐标注**！
  - 在 Colab L4 上只需 **~45 分钟（~3 CU）** 就能把 **A1（`AuT-184M + 2× Upsample + CTC`）** 跑出一版 PoC，直接在 400 条冻结盲测集上和 `fun-asr-nano-ctc-int8`（252 MB，10.92%）及 `Cohere 2.0 Nano`（494 MB，8.24%）同台肉搏，立刻验证 `AuT-184M` 的纯 CTC 精度底牌！

### 方案 B（备选：Apache-2.0 `Fun-ASR-Nano-2512` 编码器改造）
- 抽取 Apache-2.0 `FunAudioLLM/Fun-ASR-Nano-2512` 里的 `SenseVoiceEncoderSmall` + Adapter，做 INT4/INT8 混合量化（将现有 `252 MB` INT8 压至 **~150 MB**），并用 1,000h 英文（LibriSpeech + LibriHeavy）+ 教师伪标精调补齐其英文短板（当前 `fun-asr-nano-ctc-int8` 的 FLEURS-zh 7.78% / ASCEND 22.33% 已经很强，主要拖后腿的是 FLEURS-en 12.87%）。
- **劣于方案 A 之处**：`Qwen3-ASR` 的 `AuT-184M` 在英文与噪声鲁棒性上原生大幅领先 `SenseVoiceEncoderSmall`（Qwen3-ASR Libri-other 4.23% vs FunASR-Nano-CTC 10.10%）。

### 方案 C（100% 从零洁净室权重，MPL-2.0）：`Zipformer-CTC / Transducer`（~90–140M）+ 双教师（Qwen3-ASR-1.7B + FireRedASR2）在 1,500h Zero-SA 语料上蒸馏
- **体积**：**~100–140 MB (INT8)**，纯从零初始化权重（与 KBertViTs 同款洁净室归属）。
- **风险**：缺少 4,000 万小时预训练底座，仅靠 ~380h 免费合规中文真实语音，在复杂口音/中英混说/远场噪声上**较难稳定压过 Cohere 8.24%**（更可能落在 9%–13% 区间）。

---

## 5. 未证实（需实测验证，不可当作既成事实）

1. **`AuT-184M` 单拆后直接接 2× 上采样 CTC 头（方案 A1）在 400 条冻结盲测集上的实际 MER 上限**：虽然 `AuT-184M` 在 `Qwen3-ASR-0.6B` 完整体系下支撑了 `5.75%` 综合 MER，但该编码器原始预训练目标是配合 LLM 解码器而非 CTC 帧对齐；剥离 LLM 后单靠 CTC（或 CTC + 2L Cross-Attn）在 1,000–1,500h 合规语料下能否实测达到 **≤ 8.0% 综合 MER**，**尚未有公开论文或仓库给出直接数据，必须通过 PoC 实测验证**。
2. **`AuT-184M` 做 INT4/INT8 混合量化后的声学掉点幅度**：Whisper/Conformer 编码器通常对 INT8 几乎无损（< 0.2%），但在 INT4 权重下部分注意力/FFN 层可能出现 0.5%–2% 掉点，需导出 ONNX 后用 400 条盲测集逐层敏感度实测。
3. **`AuT-184M` 在纯 4 线程桌面 CPU (`onnxruntime-node`) 上的真实延迟**：其动态窗口注意力（1s–8s）导出为静态/分桶 ONNX 后的实际 P50 延迟（预期 ~60–110 ms）尚未实机跑测。

---

## 6. 未解问题（待决策）

1. **是否立刻用现成 Drive 数据在 Colab 跑一轮 45 分钟（~3 CU）的方案 A1 vs A2 极速验证 PoC？**
   - 方案 A1（`AuT-184M + 2× Upsample + CTC`）：~125–190 MB，非自回归极速，先看 400 条盲测能否直接逼近/打穿 `fun-asr-nano-ctc` (10.92%) 与 `Cohere` (8.24%)。
   - 方案 A2（`AuT-184M + 2L Cross-Attention Decoder`）：~145–165 MB，带原生标点与更强混说建模。
2. **是否同步将 Zero-SA 训练语料从当前的 42h 扩容至 ~400–1,200h**（AISHELL-1 全量 178h + AISHELL-3 85h + LibriSpeech 100h/360h + Common Voice zh）以彻底补齐英文与中文泛化短板？（你有 2,686 CU，Colab A100/L4 足够覆盖。）
3. **最终交付形态是否接受“约 145–185 MB 的 `AuT-184M + 浅解码头` + 可选 ~15 MB 轻量语言模型/标点重打分”**，还是强要求严格单文件 ≤ 150 MB？
