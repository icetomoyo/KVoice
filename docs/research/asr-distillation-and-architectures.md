# 桌面端中英混说离线 ASR（Offline-on-VAD）前沿与成熟方案、蒸馏路线及合规语料调研

> **TL;DR（结论摘要）**：在已锁定 **Offline-on-VAD/Turn（收句后 200–300 ms 整句出字）** 与 **纯 CPU `onnxruntime-node`、零 SA / 零 NC 商用合规** 前提下，**非自回归 / 极少步解码架构（SAN-M CTC、Zipformer-CTC/Transducer、FastConformer-TDT、Paraformer CIF）** 在 CPU 延迟与包体上显著优于自回归 Audio-LLM；**2025–2026 最强商用合规教师已是 `Qwen3-ASR`（0.6B/1.7B，Apache-2.0）与 `FireRedASR2`（AED 1.1B / LLM 8B+，Apache-2.0）**；由于纯免费 Zero-SA/Zero-NC 中文真实语料总量偏紧（约 500–600 h 已验证，加 Common Voice 未验证待清洗可达 ~1,300 h），**最务实的高上限路径是用 Apache-2.0 强教师做伪标签清洗 + 软蒸馏 + 适度 TTS 中英混说补盲，并通过小规模 A/B PoC 对比“路线 A（从零蒸馏轻量 Zipformer/Conformer-CTC）”与“路线 B（MIT/Apache-2.0 强底座剪枝蒸馏瘦身）”**。

---

## 1. 调研背景与硬约束

本调研服务于 KVoice 全链路自研语音前端的 **ASR 选型与权重自主度决策**，前置约束已锁定：

1. **交互形态**：配合 KVoice 已落地的 [`kvoice-turn-hybrid`](../../README.zh-CN.md)（v0.2.1，17.26 MB，内置 Silero VAD v5），采用 **Offline-on-VAD/Turn**——用户收句后送入完整短句音频，目标在普通桌面 CPU 上 **200–300 ms 内整句出字**（无需强求低延迟因果 chunk streaming）。
2. **部署环境**：零 Python、零 PyTorch，优先纯 CPU `onnxruntime-node`（可按平台降级 DirectML/CoreML），单卡训练硬件为本机 **RTX 5080 16GB**。
3. **合规红线**：严格 **Zero-SA（无 ShareAlike 传染）+ Zero-NC（无非商限制）**，可安全随 KBot 商业闭源分发（保留标准署名）。

---

## 2. 成熟量产方案 vs 2025–2026 前沿方案全景对比

### 2.1 主流架构家族与代表模型

| 阵营 | 代表模型 / 架构 | 参数量 / INT8 体积 | 解码范式 | CPU 速度与离线友好度 | 代码 / 权重许可（Primary Source） | 在 KVoice 中的定位 |
|---|---|---|---|---|---|---|
| **成熟 · 非自回归 CTC** | **SenseVoiceSmall**（SAN-M 编码器 + CTC，Alibaba FunAudioLLM） | `234M` / INT8 ONNX `~239 MB`（RAM ~570–730 MB） | 单次前向非自回归（兼带 LID/情感/事件） | 极快：桌面 CPU（如 i5-12600KF）`RTF ~0.04`，6 s 音频约 `200–220 ms`（上游报 10 s 约 70 ms） | 代码 MIT；**权重为 FunASR `MODEL_LICENSE`**（允许商用需署名，含第 3 条免责与第 4 条社区行为撤销条款） | **速度与精度标杆**；需确认是否接受非标准 OSI 的 `MODEL_LICENSE` |
| **成熟 · 非自回归 CIF** | **Paraformer-zh**（SAN-M + CIF 预测器 + GLM 采样器，Alibaba FunASR） | `~220M` / INT8 ONNX `~220 MB` | 单步并行非自回归（CIF 预测字数） | 极快：论文报 V100 较自回归 Transformer 快 `>10×`，CPU 端无逐 token 循环开销 | 代码 MIT；FunASR 生态/模型多采用 Apache-2.0 或 FunASR `MODEL_LICENSE`（需按具体模型卡核对） | 成熟中文离线底座参考，非自回归结构清晰 |
| **成熟 · U-Net 降采样编码器** | **Zipformer**（`k2-fsa/icefall`，CTC 或 Pruned RNN-T） | 可按需定制 `20M–80M`（INT8 `~30–100 MB`） | CTC 单步 或 Pruned Transducer | 极快：中层降帧率减少自注意力开销，经 `sherpa-onnx` 导出在 CPU 上常规 `RTF < 0.1` | **代码 Apache-2.0**；自研从零训练权重 100% 自主（MPL-2.0） | **路线 A（从零蒸馏自研轻量模型）头号候选架构** |
| **成熟 · 跳帧 Transducer** | **FastConformer + TDT**（Token-and-Duration Transducer，NVIDIA NeMo / Parakeet-TDT） | 官方 `0.6B`；可按需缩至 `40M–120M` | 联合预测 Token + 持续帧数，大幅跳过空白帧 | 较快：8× 深度可分离卷积下采样；`0.6B` 版多核 CPU `RTF ~0.3–0.7`，缩容后更快 | NVIDIA `parakeet-tdt-0.6b-v2/v3` 权重 **CC-BY-4.0**（但以英文/欧语为主）；TDT 算法与 NeMo 代码 **Apache-2.0** | 架构思路极佳，适合路线 A 中等体量学生借鉴 |
| **成熟 · 剪枝 Encoder-Decoder** | **Whisper / Distil-Whisper / `whisper-large-v3-turbo`**（OpenAI / HuggingFace） | `tiny` 39M / `base` 74M / `small` 244M / `v3-turbo` 809M | 自回归 Decoder（剪至 2–4 层后加速 `~6×`） | 中等：30 s 固定窗 padding 对短句不划算；Encoder 占大头，需进一步剪 Encoder 或转 CTC | **MIT License**（代码与权重全宽松，无额外附加条款） | **路线 B（最干净 MIT 底座剪枝/改接 CTC 蒸馏）头号候选** |
| **前沿（2025–2026）· Audio-LLM** | **Qwen3-ASR-0.6B / 1.7B**（Whisper 风格 Encoder + Qwen3 LLM Decoder，附 `Qwen3-ForcedAligner-0.6B`） | `0.6B` / `1.7B` | 自回归 LLM 解码（原生支持 52 语种/方言与流式） | 0.6B 高并发吞吐极高（TTFT 92 ms），但纯 CPU 单流 ONNX 包体与自回归延迟偏重 | **Apache-2.0**（代码与权重完全商用友好） | **顶级离线教师模型**（伪标签清洗 + 软蒸馏）+ 高配端可选档 |
| **前沿（2025–2026）· 双轨工业级** | **FireRedASR2-AED / LLM**（小红书 FireRedTeam，附 FireRedVAD / LID / Punc） | `AED 1.1B`（Conformer+Transformer）/ `LLM 8B+` | AED 或 Encoder-Adapter-LLM | AED 1.1B 中英文与方言极强，但对纯 CPU 默认端侧偏重 | **Apache-2.0**（代码与权重完全商用友好） | **中文/中英混说顶级离线教师模型**（与 Qwen3-ASR 交叉投票清洗伪标签） |
| **前沿（2025–2026）· Audio-LLM 轻量化** | **Fun-ASR-Nano**（SenseVoice SAN-M Encoder + 2 层 Adapter + Qwen3 0.8B） | `~0.8B` | 自回归 LLM 解码（支持热词/方言） | 量化（Q4/Q8）在边缘端 `RTF ~0.10–0.26`（视平台/加速而定），纯 CPU 仍重于非自回归小模型 | 代码与集成 **Apache-2.0**（具体权重卡需按版本核对） | 参考范式（SAN-M + 轻底座）及高配端备选 |
| **前沿 · 边缘变长 RoPE** | **Moonshine**（Useful Sensors，免 30 s 补零的变长编码器） | 极小（几十 MB 级） | 变长 RoPE Encoder-Decoder | 极快（短句无 30 s 补零浪费） | ⚠️ **合规陷阱**：英文与部分流式版为 MIT，但**中文（Tiny Mandarin 等非流式多语权重）采用非商用的 Moonshine Community License** | **仅借鉴架构思想（变长免 30 s 补零），严禁复用其中文权重** |

**引用来源（Primary Sources）**：
- SenseVoice 仓库与架构：[GitHub `FunAudioLLM/SenseVoice` / `QwenAudio/SenseVoice`](https://github.com/QwenAudio/SenseVoice)，HuggingFace 量化与 RTF 记录 [`nocmt/SenseVoiceSmall-INT8-ONNX`](https://huggingface.co/nocmt/SenseVoiceSmall-INT8-ONNX) 与 `sherpa-onnx` 文档；许可条款见 [`modelscope/FunASR/blob/main/MODEL_LICENSE`](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)。
- Paraformer 论文：Gao et al., *"Paraformer: Fast and Accurate Parallel Transformer for Non-autoregressive End-to-End Speech Recognition"*, [arXiv:2206.08317](https://arxiv.org/abs/2206.08317)。
- Zipformer 论文与仓库：Yao et al., *"Zipformer: A faster and better encoder for automatic speech recognition"*, [arXiv:2310.11230](https://arxiv.org/abs/2310.11230)，[`k2-fsa/icefall`](https://github.com/k2-fsa/icefall)。
- FastConformer-TDT 论文与模型卡：Xu et al., *"Efficient Sequence Transduction by Jointly Predicting Tokens and Durations"*, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)；HuggingFace `nvidia/parakeet-tdt-0.6b-v2` / `v3`（CC-BY-4.0）。
- Distil-Whisper 与 Whisper Turbo：Gandhi, von Platen & Rush, *"Distil-Whisper: Robust Knowledge Distillation via Large-Scale Pseudo Labelling"*, [arXiv:2311.00430](https://arxiv.org/abs/2311.00430)；`openai/whisper-large-v3-turbo`（MIT，32 Encoder + 4 Decoder）。
- Qwen3-ASR：[`QwenLM/Qwen3-ASR`](https://github.com/QwenLM/Qwen3-ASR) 与 HuggingFace Collection [`Qwen/qwen3-asr`](https://huggingface.co/collections/Qwen/qwen3-asr)（Apache-2.0），官方技术报告显示 `Qwen3-ASR-0.6B` 在 AISHELL-2 CER `3.15%`、SpeechIO `3.44%`、FLEURS-zh `2.88%`、Common Voice zh `6.89%`。
- FireRedASR / FireRedASR2S：[`FireRedTeam/FireRedASR`](https://github.com/FireRedTeam/FireRedASR) / `FireRedASR2S`（Apache-2.0）。
- Fun-ASR-Nano：[`QwenAudio/Fun-ASR`](https://github.com/QwenAudio/Fun-ASR)（Apache-2.0）。
- Moonshine 许可区分：[`usefulsensors/moonshine`](https://github.com/usefulsensors/moonshine) README 与 LICENSE（英文/部分流式 MIT，中文多语权重为非商 Moonshine Community License）。

---

### 2.2 2024–2026 前沿蒸馏、剪枝与合成数据增广方法

1. **Decoder 极简剪枝 + 大规模伪标签蒸馏（Distil-Whisper / Turbo 范式）**
   - 保留强 Encoder，把自回归 Decoder 从 32 层裁到 2–4 层，利用大教师对弱标注语音生成伪标签并叠加 KL 散度蒸馏，提速约 `6×` 而 WER 落差 `< 1%`（Gandhi et al., [arXiv:2311.00430](https://arxiv.org/abs/2311.00430)）。
2. **Encoder 剪层 + 无标注知识蒸馏恢复（2026 前沿）**
   - *"Six Layers Less: Encoder Pruning for Whisper with Label-Free Recovery"*（Aagaard & Detlefsen, Sept 2026, [arXiv:2609.27980](https://arxiv.org/abs/2609.27980)）证明：通过逐层留一（leave-one-layer-out）WER 敏感度排序，可直接剪掉 Whisper Encoder 约 18.5%（6 层），且无需改推理代码，仅用**无标注语音的知识蒸馏**即可恢复精度。
3. **Pruned CTC + 大词表 / LLM-CTC 非自回归化（2026 前沿）**
   - *"Pruned CTC for Memory-Efficient Large-Vocabulary ASR Training"*（Sept 2026, [arXiv:2609.33645](https://arxiv.org/abs/2609.33645)）在 Zipformer-M Encoder 与大词表上通过剪枝对齐大幅降低 CTC 显存占用，推动非自回归高速识别与大模型词表融合。
4. **剪枝 Transducer 边界共享与多损失蒸馏（Interspeech 2025）**
   - *"Knowledge Distillation Method for Pruned RNN-T Models via Pruning Bounds Sharing and Losses Confusion"*（ISCA Archive 2025）表明，在大教师指导下对剪枝小 RNN-T 共享剪枝边界并做多损失蒸馏，CER 显著低于同体量从零训练模型。
5. **TTS 合成数据增广的实证边界（2024–2026 中英混说与 OOV 文献）**
   - **能做什么**：用 LLM（基于等价约束理论 SECT）构造自然中英混说文本 + 偏好学习/语码转换指数（CMI）约束的多语 TTS 合成，可显著降低中英混合错误率（MER，如在 SEAME 开发集上将 Whisper Large 的 MER 从 `12.1% / 17.8%` 降至 `8.9% / 14.2%`）；结合音高/说话人属性扰动的合成数据可将 OOV 专有词 WER 相对降低最高达 `35%`。
   - **不能做什么（核心红线）**：纯合成替代真实语音会撞上明显的声学失配天花板（真实语音底座不可省略）；经验甜点一般在真实语料基底上叠加适度比例（单领域增广常见 1×–2× 或总池 15%–25% 补盲），无限制堆砌同质合成音频反而引发收益递减与真实麦克风退化（见 2024–2026 arXiv / ACL Anthology 多篇合成语音增广研究）。

---

## 3. 零 SA / 零 NC 商用合规真实语料核查表

> **关键核查发现**：此前部分文档（包括 KVoice 现有 `NOTICE`）将 `AISHELL-4` 误记为 Apache-2.0；经直接查证 OpenSLR SLR111 与 HuggingFace 卡片，**`AISHELL-4` 为 `CC-BY-SA-4.0`**，必须在严格 Zero-SA 商用训练集里排除。

### 3.1 商用白名单（Zero-SA & Zero-NC，已核查 Primary Source）

| 数据集 | 语种与体量 | 官方许可（Primary Source） | 用途与处理建议 |
|---|---|---|---|
| **AISHELL-1 (`SLR33`)** | 普通话 `~178 h` | **Apache-2.0**（[OpenSLR 33](https://www.openslr.org/33/)） | 中文纯净真实语音核心基底 |
| **AISHELL-3 (`SLR93`)** | 普通话 `~85 h`（多说话人） | **Apache-2.0**（[OpenSLR 93](https://www.openslr.org/93/)） | 中文多音色真实基底（同时可辅以加噪/混响） |
| **THCHS-30 (`SLR18`)** | 普通话 `~30 h` | **Apache-2.0**（[OpenSLR 18](https://www.openslr.org/18/)） | 中文补充基底 |
| **Mozilla Common Voice `zh-CN` / `zh-HK`** | `zh-CN` 总录制 `~1,075 h`（已验证 `~240 h`）；`zh-HK` `~143 h`（已验证 `~108 h`） | **CC0-1.0 公有领域**（Mozilla Data Collective） | **最大免费合规中文宝库**：真实麦克风口音与噪声丰富，但原始标注较脏——**正好用 `Qwen3-ASR-1.7B` + `FireRedASR2-AED` 双教师一致性过滤重标，把未验证的 ~800 h 也榨出可用真语音** |
| **LibriSpeech (`SLR12`)** | 英语 `~960 h` | **CC-BY-4.0**（[OpenSLR 12](https://www.openslr.org/12/)） | 英文标准基底 |
| **LibriHeavy** | 英语 `50,000 h`（含标点与大小写） | **Apache-2.0**（HuggingFace / arXiv 论文） | 按需抽取 1,000–2,000 h 覆盖英文与标点/大小写 |
| **MUSAN (`SLR17`)** | 噪声 / 音乐 / 干扰人声 | **CC-BY-4.0**（[OpenSLR 17](https://www.openslr.org/17/)） | 动态加噪增广（全链路 VAD/KWS/NS/ASR 通用） |
| **RIRS_NOISES (`SLR28`)** | 真实与模拟房间脉冲响应 + 点源噪声 | **Apache-2.0**（[OpenSLR 28](https://www.openslr.org/28/)） | 模拟桌面房间混响与远场（全链路通用） |

### 3.2 明确排除黑名单（非商 / 传染 / 版权不明，严禁进入商用训练集）

| 数据集 | 实际许可 / 风险（Primary Source） | 排除原因 |
|---|---|---|
| **AISHELL-4 (`SLR111`)** | **CC-BY-SA-4.0**（[OpenSLR 111](https://www.openslr.org/111/) / HF `AISHELL/AISHELL-4`） | ShareAlike 传染风险（违反 Zero-SA 红线） |
| **AISHELL-2** | 定制学术协议（仅限免费学术研究，商用需联系 AISHELL 单独授权） | 禁止免费商用 |
| **WenetSpeech / WenetSpeech4TTS** | 声明仅限非商用途，且底层抓取自视频/播客，版权归属原上传者 | 非商 + 原始音频版权高风险 |
| **KeSpeech** | 定制非商协议（明文禁止商用与再分发） | 严格非商 |
| **Emilia（原始 101k h）** | **CC-BY-NC-4.0**（仅 `Emilia-Pipe` 代码为 Apache-2.0；YODAS 子集另计需逐条复核原始视频源） | 非商限制 |
| **ST-CMDS (`SLR38`) / Primewords (`SLR47`) / Aidatatang_200zh (`SLR62`) / MagicData (`SLR68`)** | **CC-BY-NC-ND-4.0**（OpenSLR 各页面；SLR62 另已按权利人要求撤回） | 严格非商且禁止衍生 |

---

## 4. 三条 ASR 落地路线深度对比（供 A3 决策）

结合上述前沿与成熟方案，KVoice 自研 ASR 实际上有三条清晰可选的工程路线：

| 维度 | 路线 A：100% 从零随机初始化 + 强教师蒸馏（Zipformer-CTC / FastConformer-TDT） | 路线 B：MIT / Apache-2.0 强底座剪枝 + 蒸馏瘦身（如 Whisper-small/turbo 剪层或改接 CTC） | 路线 C：直接复用 0.6B–0.8B 开源底座轻量微调（Qwen3-ASR-0.6B / Fun-ASR-Nano） |
|---|---|---|---|
| **权重自主度** | **最高（100% 自主权重，洁净室 MPL-2.0）** | **中高（合规衍生剪枝蒸馏权重，MIT/Apache-2.0 闭源商用完全合法）** | 低（本质是上游大模型量化/LoRA 微调版） |
| **端侧体积与 CPU 延迟** | **最优**：`40–100 MB` INT8，纯 CPU `RTF < 0.1`（5 s 句约 `100–250 ms`） | **优秀**：若剪 Encoder + 极浅 Decoder 或转非自回归 CTC，可压至 `80–160 MB`、`RTF ~0.1–0.2` | **偏重**：INT4/INT8 仍需 `350–600 MB+`，纯 CPU 自回归解码易超 `300 ms` 预算 |
| **免费零 SA 语料下的精度天花板** | **最大风险点**：中文免费合规真语音仅 ~500–1,300 h（含清洗后 Common Voice），桌面近场标准普通话 + 中英术语可达标，但重口音/强噪声泛化弱于大厂数万小时预训练底座 | **天花板显著更高**：合法继承上游在海量多语数据上学到的底层声学鲁棒性（口音、远场、噪声抗性），再用合规语料 + 强教师蒸馏恢复/强化中英混说 | **精度天花板最高**（尤其方言与长尾术语） |
| **单卡 RTX 5080 (16GB) 训练成本** | 中高（从零收敛约需数天至 1–2 周，加双教师离线打标预处理） | **低–中（1–3 天即可出可评测结果）** | 极低（LoRA 几小时） |
| **补盲成本** | 若实测近场差一口气，需补 30–50 h 合规自采近场真实语料 | 少量 KBertViTs 合成中英技术术语补盲即可见效 | 几乎不需补盲，甚至可走热词/Prompt |

**综合推荐**：
- **不要一开始靠拍脑袋二选一**，因为我们在 RTX 5080 上完全具备低成本实测条件：**用同一份 M0 真实麦克风评测集（200–300 句）+ 同一份双教师清洗后的 Zero-SA 语料池，先跑 1 周的小规模 A vs B PoC**（路线 A：`Zipformer-CTC ~40–60M` + Qwen3-ASR/FireRedASR2 蒸馏；路线 B：`Whisper-small (MIT)` 剪层/转 CTC 或浅 Decoder 蒸馏），用真实近场 CER、中英术语准确率、纯 CPU RTF 与 ONNX 体积四项硬指标拍板；而 **`Qwen3-ASR-0.6B` / `1.7B`（Apache-2.0）** 无论如何都先作为**离线教师引擎**进入我们的训练工具链（`.venv-teacher` 隔离）。

---

## 5. 未证实（待本地实测补齐）

以下事实缺乏同硬件条件下的第一方实测数据，不可在 PoC 前直接当作承诺：

1. **`Common Voice zh-CN` 未验证子集（约 800 h）的实际清洗留存率**：经 `Qwen3-ASR-1.7B` + `FireRedASR2-AED` 双教师一致性过滤后，真正高置信可用的真实普通话小时数需本地跑一遍实测。
2. **`Qwen3-ASR-0.6B` 与 `Fun-ASR-Nano` 在无独显普通 Windows x64 CPU + `onnxruntime-node` 下的单句真实 P95 延迟与内存峰值**：现有社区多为 GPU / MLX / TensorRT 数据，缺乏单机纯 CPU `onnxruntime-node` 实测。
3. **`Whisper-small (MIT)` 改接非自回归 CTC（或 Encoder 剪 4–6 层）后在桌面中英混说短句上的 CER 损失曲线**：需在 M2 PoC 中直接实测对比。
4. **`SenseVoiceSmall` 权重 `MODEL_LICENSE` 第 3/4 条的法务边界**：虽官方 Issue 确认允许商业部署，但其非标准 OSI 协议，是否纳入路线 B 底座候选需人工法务偏好拍板。

---

## 6. 未解问题（待人工拍板）

1. **A3（ASR 权重自主度与路线选择）**：看过成熟与前沿方案对比后，倾向直接做 **A vs B 双路线小规模 PoC 用实测拍板**，还是提前锁定 **路线 A（100% 从零洁净室）** 或 **路线 B（MIT/Apache-2.0 剪枝蒸馏）**？
2. **许可证洁癖边界**：路线 B 的底座与教师是否严格限定在 **标准 OSI 宽松协议（MIT / Apache-2.0 / BSD）**，还是也接受带 `MODEL_LICENSE` 的 `SenseVoiceSmall`？
3. **已有 `kvoice-turn-hybrid` 的 `AISHELL-4` 复核**：是否要在 M0 同步核查 `kvoice-turn-hybrid` 原始下载的 AISHELL-4 协议文件，并决定是否安排一版剔除 AISHELL-4 的 `v0.2.2` 复训？
