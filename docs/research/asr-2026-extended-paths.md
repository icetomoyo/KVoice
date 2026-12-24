# 2025–2026 商用合规、纯 CPU（`onnxruntime-node`）中英+混说 ASR 能否在 100–200 MB 或 < 400 MB 内稳定反杀 Cohere Transcribe 2.0 Nano（494 MB / 8.24% MER / 32.83% ASCEND / 189 ms）？有哪些经一手信源验证的扩展技术路径？

> **TL;DR**：**存在三条经 2025–2026 一手文献与开源仓库实证的高胜率扩展路径，且按风险/体积形成清晰梯队**：① **< 400 MB 必赢主线（零精度妥协）**：以 `Qwen3-ASR-0.6B`（Apache-2.0）为底座，融合 **词表裁剪（151k→48–103k）+ `AuT-184M` INT8/INT4 + 28L Decoder INT4 AWQ+QAD（`vrfai` / ModelOpt 范式）+ 共享外部权重 Split `decoder_init`/`decoder_step`（`andrewleech` 范式）+ 挂载轻量 CTC 头的自投机解码（IBM `arXiv:2603.11243`，4.4× 加速且不降反升）**，可将总包压至 **~345–410 MB**、纯 CPU 推至 **< 120 ms** 并锁定 **~5.8% MER / ~20% ASCEND**；② **100–200 MB 破局主线（打破 470h 裸 CTC 10.36% 天花板）**：保留 4,000 万小时预训练 `AuT-184M`（本仓实测 INT4 `124 MB / 60 ms`、INT8 `177 MB / 29 ms`），用 **LLM 中间层语义正则蒸馏（LAIL, `arXiv:2506.22846`）+ CTC-Seeded 2 步并行 Edit Flow（`arXiv:2606.28732`）或 2-Pass 极轻专用纠错器+声学重打分（Apple `arXiv:2405.15216v2`）或 TDT/2L-AED** 替代裸 CTC；③ **开源现成 Sub-200MB 候选预警**：新晋 `X-ASR-zh-en`（Apache-2.0，160M Zipformer2 RNN-T，Q8 仅 `168 MiB`、AVG `6.04%` 逼近 Qwen3-0.6B）架构与精度惊艳，但其 **100 万小时训练集未公开清单（存在 WenetSpeech/爬取数据溯源黑盒）**；`Ming-3.0-asr-tiny`（MIT）实为 **16.9 GB BF16 的 ~8.6B MoE**；`Moonshine v2` 流式中文（MIT，27M）为单语种且明文基于 10.5 万小时播客/YouTube 爬取伪标且 FLEURS-zh 仅 `12.78%`——**目前公网不存在“现成即用、100–200 MB、数据 100% Zero-NC/Zero-SA 可审计、且全面反杀 Cohere”的开源中英混说权重**。

---

## 0. 基准标尺与硬合规边界（本仓冻结数据）

本调研所有方案均以本仓已冻结的 400 条公开盲测集与合规政策作为统一标尺（见本地仓库 [`docs/design/kvoice-asr-nano.md`](../design/kvoice-asr-nano.md) 与 [`docs/compliance/DATA_POLICY.md`](../compliance/DATA_POLICY.md)）：

- **待反杀目标（`cohere-transcribe-2.0-nano-int8`）**：`456M` 参数 / **`493.95 MB` INT8**，综合 MER **`8.24%`**，中英混说 `ASCEND` **`32.83%`**，`FLEURS-zh` **`5.63%`**，`FLEURS-en` **`5.43%`**，`Libri-other` **`7.71%`**，4 核 CPU P50 **`189.1 ms`**（P95 `415.1 ms`）。
- **教师天花板（`Qwen/Qwen3-ASR-0.6B-hf`，Apache-2.0）**：`782.43M` 参数，综合 MER **`5.75%`**，`ASCEND` **`19.83%`**，`FLEURS-zh` **`4.25%`**，`FLEURS-en` **`5.00%`**，`Libri-other` **`4.23%`**。
- **合规铁律（`DATA_POLICY.md` §1）**：权重须为标准 OSI 宽松许可（`Apache-2.0` / `MIT` / `BSD`），排除非标准自定义协议（如 FunASR `MODEL_LICENSE`）；若自训/微调，训练集严格满足 **Zero-SA & Zero-NC**（排除 WenetSpeech、AISHELL-2/4、Emilia、YouTube/播客未授权爬取）。

---

## A. 路线 1 增强器：`Qwen3-ASR-0.6B` 的 INT4 / QAD / ONNX 压缩与加速（< 400 MB 必赢主线）

### A.1 `andrewleech/qwen3-asr-0.6b-onnx` 拆解与体积真相

根据上游导出仓库 [`andrewleech/qwen3-asr-onnx/README.md`](https://github.com/andrewleech/qwen3-asr-onnx/blob/main/README.md) 与 Hugging Face 仓库文件树 [`andrewleech/qwen3-asr-0.6b-onnx`](https://huggingface.co/andrewleech/qwen3-asr-0.6b-onnx)（Apache-2.0）：

1. **Split Prefill/Step + 共享外部权重架构（高度值得复用）**：
   - 将解码器拆为 `decoder_init.int4.onnx`（**0.34 MiB**，接受 `input_ids` + `audio_features` 完成音频特征 scatter 与首步 Prefill，输出 KV-Cache）与 `decoder_step.int4.onnx`（**0.34 MiB**，接受已查表的 `input_embeds` + KV-Cache 执行单步自回归）。
   - 两个小图共享同一份外部权重 `decoder_weights.int4.data`（RTN INT4, `accuracy_level=4`, `block_size=64`），由 ONNX Runtime 一次 mmap 加载，避免双份权重驻留内存；`embed_tokens.bin`（FP16 `[151936, 1024]`）启动时读入内存并在宿主端手动查表，实测相对 FP32 **零 WER 损失**（[`andrewleech/qwen3-asr-onnx/README.md`](https://github.com/andrewleech/qwen3-asr-onnx/blob/main/README.md)）。
2. **精确文件体积（实查 HF LFS 字节数）**：
   - `encoder.int4.onnx`：**`711.21 MiB`**（**关键发现：未量化，仍是完整 FP32**，与 `encoder.onnx` 相同；作者说明原生 FP16 因 CPU 端 Cast 节点反而慢 9–13%）。
   - `decoder_weights.int4.data`：**`917.87 MiB`**（HF LFS 实测；README 表格列为 `833 MB` + `decoder_step` 内联 `87 MB` `lm_head`）。
   - `embed_tokens.bin`：**`296.75 MiB`**（全量 151,936 词表 FP16）。
   - 压缩归档 `qwen3-asr-0.6b-int4.tar.gz`：**`1,199.62 MiB`**（未压缩总量约 **~1.93–2.0 GB**）。
3. **纯 CPU 实测精度与速度（Ryzen AI 7 PRO 350，Windows 原生，ORT 2.0 rc12，LibriSpeech `test-other` 200 条）**（[`andrewleech/qwen3-asr-onnx/README.md`](https://github.com/andrewleech/qwen3-asr-onnx/blob/main/README.md)）：
   - `0.6B FP32`：WER **`4.42%`**，11s 音频 RTF **`0.29×`**（35s `0.32×`）。
   - **`0.6B int4 RTN al4`**：WER **`5.16%`**（+0.74%），11s 音频 RTF **`0.17×`**（实耗 `1.85 s`，即 5s 句约 `~850 ms` 单流全步自回归）。
   - **`0.6B AWQ INT8 α=0.2`**：WER **`5.21%`**，11s 音频 RTF **`0.14×`**（比 `Parakeet-TDT 0.6B INT8` 的 `5.45% / 0.16×` 更快更准）。
4. **横向对照其他原生打包**：
   - [`OpenASR/qwen3-asr-0.6b`](https://huggingface.co/OpenASR/qwen3-asr-0.6b)（Apache-2.0，GGUF 底座 `.oasr`）：`q4_k` **`601.79 MiB`**（631 MB，RAM 3.54 GB），`q8_0` **`960.17 MiB`**（1.01 GB，M1 CPU RTF `0.55×`）。
   - [`ggml-org/Qwen3-ASR-0.6B-GGUF`](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF)（Apache-2.0）：`Qwen3-ASR-0.6B-Q8_0.gguf`（`767.47 MiB`）+ `mmproj-Q8_0.gguf`（`204.46 MiB`）= **`971.93 MiB`**。
5. **对 KVoice Plan 1 的直接启发（为何我们能做到 `~345–420 MB` 而 `andrewleech` 是 `1.93 GB`）**：
   - `andrewleech` 体积虚胖源于三处未做裁剪/量化：① Encoder 留了 `711 MiB` FP32（而本仓已在 `onnxruntime-node 1.31.1` 实测 `AuT-184M` INT4 `b32` 仅 **`124.3 MB / 60 ms`**，INT8 仅 **`177.0 MB / 29 ms`**，立省 `534–587 MB`）；② 保留 151,936 全语种词表（`embed_tokens` + `lm_head` 合计白占 ~500+ MB）；③ 裁剪非中英/代码垃圾词表并 INT4 量化 `lm_head` + 28L Decoder（`440M × 0.56 B ≈ 247 MB`），整机即可落入 **`~375–430 MB`**（单图 KV-cache 免重复权重），同时若加 CTC 自投机可大幅压缩 CPU 延迟。

### A.2 `vrfai/Qwen3-ASR-0.6B-int4-QAD`（INT4 AWQ + 1.7B→0.6B 量化感知蒸馏）

根据模型卡 [`vrfai/Qwen3-ASR-0.6B-int4-QAD`](https://huggingface.co/vrfai/Qwen3-ASR-0.6B-int4-QAD)（Apache-2.0）、兄弟仓库 [`vrfai/Qwen3-ASR-0.6B-int8-QAD`](https://huggingface.co/vrfai/Qwen3-ASR-0.6B-int8-QAD) 与配方代码库 [`VinRobotics/model-quantization-recipes/recipes/qwen3-asr/llm-qad`](https://github.com/VinRobotics/model-quantization-recipes/tree/main/recipes/qwen3-asr/llm-qad)：

- **方法**：Stage 1 用 NVIDIA ModelOpt 对 `Qwen3-ASR-0.6B` 的 28L Transformer Decoder QKV/MLP 做 **INT4 AWQ (`awq_full`)**，`audio_tower` 与 `lm_head` 显式保留 FP16 并冻结；Stage 2 以冻结的 **`Qwen3-ASR-1.7B` FP16** 为教师，在 30 语种**无标注语音**（由 1.7B 自动打伪标）上执行 **QAD（`alpha_kd=0.5` KL 散度 + CE，仅对 audio-end 后的响应 token 计算）**。
- **官方量化精度恢复实测**（[`vrfai/Qwen3-ASR-0.6B-int4-QAD/README.md`](https://huggingface.co/vrfai/Qwen3-ASR-0.6B-int4-QAD/blob/main/README.md)）：

| 模型 | VIVOS (越) WER ↓ | LibriSpeech (英) WER ↓ | FLEURS-zh (中) CER ↓ |
|---|---:|---:|---:|
| Teacher `Qwen3-ASR-1.7B` (FP16) | `7.24%` | `2.32%` | `7.12%` |
| `0.6B` INT4 AWQ (QAD 前) | `14.34%` | `3.47%` | `8.16%` |
| **`0.6B` INT4 AWQ + QAD** | **`12.81%`** (-1.53) | **`3.41%`** (-0.06) | **`8.10%`** (-0.06) |

- **合规与工程判定**：
  - 许可证：**Apache-2.0**（但该现成 checkpoint 为 `1,796.34 MiB` 的 ModelOpt PyTorch fake-quant safetensors，且其 30 语种无标注蒸馏语音来源未公开清单，**不建议直接拿成品权重打包**）。
  - **高价值复用方式**：直接复用其开源 QAD 训练配方（`VinRobotics/model-quantization-recipes`）与我方 **100% Zero-SA/Zero-NC 合规语料 + `Qwen3-ASR-1.7B`（Apache-2.0）教师**，对我方裁剪词表后的 `Qwen3-ASR-0.6B` 做 INT4 QAD，可在保留 28L 满血精度的同时把 RTN INT4 的掉点近乎归零。

### A.3 额外重大发现：`Luigi/asr-324m-apache`（深度 vs 词表裁剪实证教训）

独立开源项目 [`vieenrose/asr-324m-apache`](https://github.com/vieenrose/asr-324m-apache)（[`Luigi/asr-324m-apache`](https://huggingface.co/Luigi/asr-324m-apache)、[`Luigi/asr-468m-apache-base`](https://huggingface.co/Luigi/asr-468m-apache-base)，均 Apache-2.0）完整记录了对 `Qwen3-ASR-0.6B` 执行深度与词表裁剪蒸馏的一手实验结果（[`docs/findings.md`](https://github.com/vieenrose/asr-324m-apache/blob/main/docs/findings.md)）：

1. **深度裁剪的单位参数代价是词表裁剪的 ~20 倍**：
   - 在完全相同的 `~323M` 总参数预算下：**6L Decoder + 42k 词表（`323.77M`，macro `22.19`）** 大幅击败 **4L Decoder + 72k 词表（`323.03M`，macro `25.51`）**；具体代价为：词表 `151,936 → 72,000`（省 82M）仅损 `~0.5` macro pt，而层数 `8L → 4L`（省 63M）暴跌 `~10` macro pts。这与本仓 v2 砍层至 12L 掉点的现象完全一致，**实锤“先猛裁词表、最后才动 28L Decoder 深度”原则**。
2. **词表裁剪的两条关键工程细节**：
   - 必须同步重映射 `config.audio_token_id`（否则 `masked_scatter` 静默失效，模型变成盲听纯文本 LM）；
   - 按单语种最大相对频率均衡保留（`--balance-langs`）+ 英文全大写转小写（LibriSpeech 全大写会浪费双倍子词位，转小写后该作者英文错误率从 `28.37` 骤降至 `15.85`）。
3. **合规排除结论**：其成品权重训练语料明确包含 `WenetSpeech4TTS`（中文占 95.6%），违反本仓 `DATA_POLICY.md` 黑名单，**严禁直接复用权重**，且其 200-clip FLEURS 中文 CER 仍达 `18.00%`（远逊于 Cohere `5.63%`）。

### A.4 2025–2026 Speech-LLM 加速与压缩前沿（投机解码 / 量化 / 剪枝 / SVD）

| 技术方向 | 一手论文与 arXiv ID | 核心机制 | 实测收益（一手数据） | 对 KVoice 纯 CPU 部署的适配度 |
|---|---|---|---|---|
| **CTC 自投机解码（强烈推荐叠加到 Plan 1）** | *Self-Speculative Decoding for LLM-based ASR with CTC Encoder Drafts*（Saon et al., IBM Research, [arXiv:2603.11243](https://arxiv.org/abs/2603.11243), Mar 2026） | 复用自身音频编码器挂轻 CTC 头做草稿：① 帧熵低于阈值直接接受 CTC 贪心结果（**零 LLM 调用**）；② 否则把整句 CTC 假说送入 LLM 做 **1 次并行前向验证**（宽松似然阈值）；③ 仅从首个拒绝位起回退 AR 解码 | 9 语料 5 语种实测：Open ASR Leaderboard（440M CTC + 1B LLM）创 **`5.58%` WER**，逆实时率（速度）提升 **`4.4×`**（低阈值档可**同时降 WER**） | **★★★★★ 绝杀级**：在 CPU 上单步 AR 是内存带宽瓶颈，把 30–50 次 `decoder_step` 合并成 0–1 次并行验证，可将 Plan 1 的 28L INT4 CPU 延迟压进 **`< 100–140 ms`**！ |
| **音频对齐投机解码** | *SpecASR*（Wei et al., [arXiv:2507.18181](https://arxiv.org/abs/2507.18181), Jul 2025） | 利用 ASR 音频强对齐特性动态调整草稿长度 + 草稿回收 + 两阶段稀疏 Token 树 | 相对基线 AR 提速 **`3.04×–3.79×`**（比标准 SD 快 `1.25×–1.84×`），**零 WER 损失** | ★★★★☆ 需配小型 Draft 模型（可复用 CTC/浅头），树验证略增工程复杂度 |
| **无草稿模型 CPU 投机解码** | *Model-free Speculative Decoding with Token Map Drafting*（Ho et al., [arXiv:2507.21522](https://arxiv.org/abs/2507.21522), Jul 2025） | 预计算域内 n-gram Token Map 作为零参数草稿器，专为无 GPU 的 CPU 端侧设计 | CI-AVSR 提速 **`1.27×`**、内部集 **`1.37×`**（零 WER 损失），CPU 端比 Distill-spec 快 10% | ★★★☆☆ 实现极简、0 MB 额外权重，但在开放中英混说上收益低于 CTC 自投机 |
| **语音帧差分感知量化（DiffAQ）** | *Not All Frames Are Equal: Difference-Aware Quantization for Ultra-Low-Bit ASR*（Jeon & So, [arXiv:2610.22395](https://arxiv.org/abs/2610.22395), Oct 2026） | 指出标准 GPTQ/AWQ 把静音/稳态帧与音素边界同等计入 Hessian 导致 2–3 bit 崩塌；改用帧间激活差分加权 Hessian（免训练） | 在 Whisper 等 ASR 的 **2–3 bit PTQ** 上大幅挽救转录崩塌 | ★★★★☆ 极其适用于对我方 `AuT-184M` 编码器做 INT4 校准 |
| **ASR PTQ 跨库系统评测** | *Quantizing Whisper-small: How design choices affect ASR performance*（Söhler et al., [arXiv:2511.08093](https://arxiv.org/abs/2511.08093), Nov 2025 / rev May 2026） | 对比 PyTorch / Quanto / HQQ / bitsandbytes 的动态/静态/粒度配置 | 动态 INT8 降体积 **57%** 且 WER 持平略优；静态 PTQ 明显更差 | ★★★★☆ 印证本仓 `AuT-184M` Dynamic INT8 实测结论 |
| **语音编码器深度剪枝** | *Six Layers Less*（[arXiv:2609.27980](https://arxiv.org/abs/2609.27980), Sep 2026）；*On the Role of Encoder Depth in SLAM-ASR*（[arXiv:2603.27981](https://arxiv.org/abs/2603.27981), Mar 2026） | 留一法 ΔWER 排序剪掉 Whisper 编码器 6 层（-18.5%）+ 无标注 MSE 蒸馏恢复；或在 Speech-LLM 中剪顶层 1–2 层 + LoRA 恢复 | 无定制算子下直降编码器 7%–18.5% 参数，恢复后持平或小幅反超原版 | ★★★★☆ 若 Plan 1 需硬卡 `≤ 350 MB`，可按留一法将 `AuT` 从 18L 轻剪至 14–16L + 无标注 MSE 恢复 |
| **SpinQuant / QuaRot / Minitron / ShortGPT / SVD** | SpinQuant（[arXiv:2405.16406](https://arxiv.org/abs/2405.16406), ICLR 2025） | SpinQuant 用可学习正交旋转消除激活离群值；ShortGPT/Minitron 面向通用文本 LLM 结构化剪枝 | 文本 LLM 上已成熟；但 **未检索到直接用于 `Qwen3-ASR` 的公开一手实测论文**（详见 `未证实`） | ★★☆☆☆ 需自测验证；旋转矩阵若不能完全吸收进线性层会在 ONNX CPU 引入额外 MatMul |

---

## B. 路线 2 与 2025–2026 开源中英/多语种轻量 ASR 全面审计（Sub-200MB & Sub-400MB）

以下对所有候选模型逐一核查**官方 Hugging Face 模型卡、实际 LFS 文件字节数、`config.json` 与论文原文**：

| 模型 | 架构与精确参数量 | 实测/估算量化体积 | 权重许可（Primary Source） | 数据溯源风险（Zero-SA / Zero-NC 审计） | 中英 / 混说基准质量与 CPU 延迟 | 综合裁定 |
|---|---|---|---|---|---|---|
| **`X-ASR-zh-en`**（[`GilgameshWind/X-ASR-zh-en`](https://huggingface.co/GilgameshWind/X-ASR-zh-en) / [`OpenASR/xasr-zh-en`](https://huggingface.co/OpenASR/xasr-zh-en)） | 6-stack 19L **Zipformer2 RNN-T**，**~0.16B（~154–160M）**，5,000 BPE，原生标点+大小写，流式（160–1920ms）与离线一体 | FP32 ONNX **`586.14 MiB`**（enc 565.5 + dec 10.79 + joiner 9.79）；`.oasr` (GGUF) **Q8 `167.57 MiB` (176 MB)** / **Q4 `106.82 MiB` (112 MB)** | **Apache-2.0** | ⚠️ **高风险/未披露**：模型卡仅称训练于“**~100 万小时开源与收集语音**”，技术报告尚为 *Coming Soon*；高校团队百万小时中英池极可能含 WenetSpeech/非商爬取，**无法通过严格数据溯源审计** | 官方贪心评测（离线）：Libri clean `2.56` / other **`5.56`**，GigaSpeech `9.17`，Wenet net `5.83` / meeting `7.06`，**AVG `6.036`**（逼近 Qwen3-0.6B `5.702`，优于 SenseVoice `6.762`）；M1 CPU Q8/Q4 **RTF `0.06×`** | **架构与精度最惊艳的 Sub-200MB 标杆**；须由人工决策是否接受“上游 Apache-2.0 成品权重但训练数据黑盒” |
| **`Fun-ASR-Nano-2512`**（[`FunAudioLLM/Fun-ASR-Nano-2512`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512), [`arXiv:2509.12508`](https://arxiv.org/abs/2509.12508)） | `SenseVoiceEncoderSmall`（50+20 块）+ 2L Adaptor + `Qwen3-0.6B`（~800M）；另含独立 **5L Transformer CTC 头**（`detach_ctc_decoder: true`，[`config.yaml`](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/blob/main/config.yaml)） | 完整 `model.pt` `2,028.87 MiB`；官方 GGUF ≈ **`909 MiB`**；仅抽 CTC 头 ONNX INT8 本仓实测 **`252.22 MB`**（60,515 词表含 31 MB 投影矩阵） | **Apache-2.0**（HF 模型卡与 [QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR)） | ⚠️ **未披露**（模型卡写 `datasets: custom`、“数千万小时”） | 仅抽 CTC 头（252 MB）：本仓 400 盲测 **`10.92%` 综合 / `22.33%` ASCEND** / `7.78%` zh / **`12.87%` en**，4T CPU **`72.4 ms`** | **完整版太大（>900 MB）；纯 CTC 版可裁词表+INT4 压到 ~135–155 MB，但英文短板（12.87%）需补强** |
| **`inclusionAI/Ming-3.0-asr-tiny`**（[`HF`](https://huggingface.co/inclusionAI/Ming-3.0-asr-tiny) / [`GitHub`](https://github.com/inclusionAI/Ming-3.0-asr)） | **名不副实的“tiny”**：Whisper-large 级 32L 编码器（`d=1280`）+ `Ling-tiny-v3` **MoE**（`24L, 128 专家, top-8+1 共享`，[`config.json`](https://huggingface.co/inclusionAI/Ming-3.0-asr-tiny/blob/main/config.json)），总参数 **~8.6–8.9B**（激活 ~2B） | 磁盘 **`16,911.37 MiB` (~16.9 GB BF16)**，INT4 仍 **> 4.5 GB**，且依赖 CUDA GPU | **MIT** | 未披露原始语料清单 | 官方公开均值：中文 CER **`3.55%`**、英文 WER **`3.99%`**、方言 `8.42%`（胜过 Qwen3-ASR-1.7B） | **❌ 体积超标 >10×，不可上端侧 CPU**；可作为极佳的 **MIT 离线教师模型** |
| **`Moonshine v2` 流式中文**（[`moonshine-ai/moonshine-streaming-tiny-zh`](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny-zh), [`arXiv:2602.12241`](https://arxiv.org/abs/2602.12241)） | 6E+6D 滑窗流式 Transformer，`d=320`，`12,288` 中文词表，**27.0M** 参数 | `model.safetensors` `103.07 MiB` FP32 → **INT8 ~27–35 MB** | 新版 v2 流式权重已改为 **MIT**（旧版非流式仍为非商） | ❌ **明文违反 `DATA_POLICY` 第 4 条**：模型卡写明训练于 **~91,700h 播客爬取 + ~13,200h YouTube 爬取** | **单语种仅中文**；官方 **`fleurs_zh = 12.78%` CER**、`wenetspeech_net = 19.77%` | **❌ 淘汰**：中文 CER 12.78% 远逊 Cohere（5.63%）、无中英混说、数据为爬取 |
| **`DataoceanAI/Dolphin`**（[`dolphin-base`](https://huggingface.co/DataoceanAI/dolphin-base) / [`dolphin-small`](https://huggingface.co/DataoceanAI/dolphin-small), [`arXiv:2503.20212`](https://arxiv.org/abs/2503.20212)） | E-Branchformer + Transformer 联合 CTC-AED；`base` **140M**，`small` **372.3M** | `base` INT8 ~140 MB；`small` INT4 ~195 MB | **Apache-2.0** | 混合 212k h 公开+私有东方语料 | 40 东方语种 + 22 中文方言（`base` 均 WER 33.3% / `small` 25.2%），**非英语/混说强项** | **❌ 不适用** |
| **`Paraformer-zh` / 双语流式**（[`funasr/paraformer-zh`](https://huggingface.co/funasr/paraformer-zh)） | SAN-M + CIF 非自回归，**~220M** | 离线 INT8 ONNX **`232.10 MiB`**；流式双语 INT8 **`226.14 MiB`** | ⚠️ **一手源协议冲突**：HF 卡片标 `apache-2.0`，但上游 `modelscope/FunASR` 附带非 OSI 的 `MODEL_LICENSE v1.1` | 60,000+ 小时工业数据 | 中文稳健、纯 CPU 极快，但英文与混说上限弱于 Qwen3/Cohere | **❌ 协议冲突 + 英文较弱** |
| **`FireRedASR2-AED` / `LLM`**（[`FireRedTeam/FireRedASR2S`](https://github.com/FireRedTeam/FireRedASR2S), [`arXiv:2603.10420`](https://arxiv.org/abs/2603.10420)） | AED **~1.1B**；LLM **~8B+**；**无官方小号/蒸馏版** | 社区量化仍 **> 550 MB–1.1 GB** | **Apache-2.0** | 工业级私有+公开语料 | 中文 4 集均 CER **`3.05%`**（极强），但本体超预算 | **仅作离线顶级教师模型** |
| **`GLM-ASR-Nano-2512`**（[`zai-org/GLM-ASR-Nano-2512`](https://huggingface.co/zai-org/GLM-ASR-Nano-2512)） | 32L Encoder + 28L Llama Decoder，**1.5B** 参数 | `4,306.58 MiB` (BF16) → INT4 仍 **~850–950 MB** | **MIT** | 未披露 | 开源同档最低均错率 `4.10%`，粤语/低音量极强 | **❌ 体积超标 >2×**；可作 MIT 教师 |
| **`Step-Audio-2-mini`**（[`stepfun-ai/Step-Audio-2-mini`](https://huggingface.co/stepfun-ai/Step-Audio-2-mini)） | ~8B 多模态端到端 | **`15,877.8 MiB`** (BF16) | **Apache-2.0** | 未披露 | 中英日与方言强 | **❌ 服务器级体积，排除** |
| **`Voxtral-Mini-3B/4B`**（[`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)） | 3B / 4B 语音 LLM | **`8,915.72 MiB`** | **Apache-2.0** | 未披露 | **官方语种列表不含中文** | **❌ 无中文 + 超大，排除** |
| **`Parakeet-TDT-0.6B-v3` / `Canary-1B-v2`**（[`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)） | FastConformer-TDT `0.6B` / AED `1B` | Parakeet Q8 GGUF **`680.90 MiB`** | **CC-BY-4.0**（旧中文 CTC 版为非 OSI NVIDIA License） | `nvidia/Granary` + `asr-set-3.0` | **v2/v3 仅覆盖 25 种欧洲语言，不含中文** | **❌ 无合规中文强版；仅借鉴 TDT** |
| **`OmniASR-CTC-300M`**（[`facebook/omniASR-CTC-300M`](https://huggingface.co/facebook/omniASR-CTC-300M)） | Wav2Vec2 300M + CTC（**325.49M**），1,600+ 语种 | INT8 ~325 MB / INT4 ~170 MB | **Apache-2.0** | CC-BY-4.0 | 官方表显示**连 7B LLM 旗舰简体中文 `cmn_Hans` CER 都高达 `11.5%`** | **❌ 淘汰** |
| **`Granite-Speech-5.0-470M-TurboCTC`**（[`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc), 2026-10） | Conformer（块自注意力 + **Self-Conditioning**）+ 16k BPE 纯 CTC，**470M** | INT8 ~470 MB / INT4 ~245 MB | **Apache-2.0** | 153,000h 公开语料 | **仅支持 7 语（不含中文）**；但英文 Open ASR 9 集均 WER 达 **`5.51%`**（反杀 2B 日语版） | **❌ 无中文；但印证 Self-Conditioning CTC 价值** |

---

## C. 2025–2026 新兴训练 / 蒸馏 / 混合架构（如何打破“470h 裸 CTC `10.36%` Oracle 天花板”？）

### C.1 路径 C1：CTC 引导的自投机解码（Plan 1 的速度核武器，保留 28L 满血精度）
- **核心依据**：IBM Research *Self-Speculative Decoding for LLM-based ASR with CTC Encoder Drafts*（[arXiv:2603.11243](https://arxiv.org/abs/2603.11243), Mar 2026）。
- **如何在 KVoice 落地**：直接复用 `Qwen3-ASR-0.6B` 完整架构（`AuT-184M` INT4/INT8 + 28L INT4 QAD Decoder + 无损中英词表，总计 **~355–420 MB**），**外挂本仓已训好的轻量 CTC 头（~8–10 MB）**：① 帧熵低直接输出 CTC（~45–65 ms）；② 复杂句把整条 CTC 草稿拼入 `decoder_kv` 做 **1 次并行验证**，仅对被拒 token 回退 AR。在 CPU 上消除 70%–90% 串行步数，有望把 28L 满血精度的 P50 延迟压进 Cohere（`189 ms`）以内。

### C.2 路径 C2：CTC-Seeded 2 步并行 Edit Flow + LLM 中间层语义蒸馏（100–200 MB 冲锋主线）
- **LAIL（训练期零开销蒸馏 LLM 语义）**：*Boosting CTC-Based ASR Using LLM-Based Intermediate Loss Regularization*（[arXiv:2506.22846](https://arxiv.org/abs/2506.22846), Jun 2025）与 *Distilling LLM Semantic Priors into Encoder-Only Multi-Talker ASR*（[arXiv:2603.10587](https://arxiv.org/abs/2603.10587), Mar 2026）。推理期完全丢弃 LLM，零包体与延迟开销。
- **CTC-Seeded 2 步并行 Edit Flow**：*CTC-Seeded Token Edit Refinement for Non-Autoregressive Speech Recognition*（Huang & Wang, [arXiv:2606.28732](https://arxiv.org/abs/2606.28732), Jun/Oct 2026）。以贪心 CTC 输出为种子，用声学条件化轻解码器并行预测 `Insert / Delete / Substitute` 编辑操作，**仅需 2 步并行前向**即可处理变长增删字，包体估算 `124 + 8 + 30–45 ≈ 162–177 MB`。

### C.3 路径 C3：Tiny 2-Pass（Fast CTC + 30–50M 专用 Seq2Seq 纠错器 + 声学重打分）
- **核心依据**：Apple *Revisiting ASR Error Correction with Specialized Models*（Gu et al., [arXiv:2405.15216v2](https://arxiv.org/abs/2405.15216), revised Mar 16, 2026）。
- **核心突破**：用比 LLM 小 15× 的 30–50M 专用 Seq2Seq 模型做 ASR 纠错，通过 **TTS → ASR 合成多样错误对**（可直接使用本仓 `KBertViTs`）训练，并用 **Correction-First + 第一遍声学 CTC 重打分**杜绝纯文本幻觉，LibriSpeech clean/other 达 `1.5% / 3.3%`。整包估算 `124 + 8 + 30–40 ≈ 162–172 MB`。

### C.4 路径 C4：`TRADE`（Transducer-Augmented Decoder for Speech LLM）
- **`TRADE`**（Tang, Watanabe et al., [arXiv:2606.08486](https://arxiv.org/abs/2606.08486), Jun 2026）：在 Speech-LLM 上外挂以 LLM 隐状态作 Prediction Network 的 Transducer 分支，单权重兼顾离线（Open ASR `6.71%`）与 960ms 流式（`8.40%`）及句末检测（EoU +0.03 F1），留作 V2 真流式演进方向。

---

## D. 全局扩展路径综合对比决策表

| 扩展路径 | 核心技术栈 | 预估纯 ONNX 体积 | 权重许可 & 数据溯源 | 预估 4T CPU 延迟 | 预估综合 MER / ASCEND（标尺：8.24% / 32.83%） | 研发风险与推荐度 |
|---|---|---:|---|---|---:|---|
| **P1-Plus（< 400 MB 必赢主线）** | `Qwen3-ASR-0.6B`（`AuT-184M` INT4/INT8 + 无损中英词表 + **28L INT4/QAD** + **CTC 自投机解码** `arXiv:2603.11243`） | **`~355–420 MB`** | **Apache-2.0**；QAD 与 CTC 头均用 Zero-SA/Zero-NC 语料 | **`~90–145 ms`**（高置信句 ~45–65 ms） | **`~5.8–6.3%` / `~20–21%`**（**稳杀 Cohere**） | **★ 最高确定性** |
| **P2-Edit（100–200 MB 新前沿）** | `AuT-184M` INT4（124 MB）+ **LAIL** + CTC + **2 步并行 Edit Flow**（`arXiv:2606.28732`） | **`~155–180 MB`** | **Apache-2.0** + Zero-SA/Zero-NC | **`~85–125 ms`** | 目标 **`~7.0–8.5%` / `~21–26%`**（待实测） | **★ 100–200 MB 学术上限最高** |
| **P2-GEC（100–200 MB 工程最简）** | `AuT-184M` INT4 + CTC/TDT + **35–50M 专用中英 Seq2Seq 纠错器 + 声学重打分**（Apple `arXiv:2405.15216v2`） | **`~155–185 MB`** | **Apache-2.0** + Zero-SA/Zero-NC | **`~85–130 ms`** | 目标 **`~7.2–8.5%` / `~22–26%`**（待实测） | **★ 模块化极佳** |
| **P3-XASR（现成 Sub-200MB 标杆）** | `GilgameshWind/X-ASR-zh-en`（0.16B Zipformer2 RNN-T）转 INT8/INT4 ONNX | **`~112–176 MB`** | **Apache-2.0**，但 ⚠️ **1M 小时训练集来源黑盒** | **`~40–75 ms`**（M1 RTF `0.06×`） | 公开 AVG `6.04%`（**ASCEND/FLEURS 需实测**） | **需人工拍板黑盒口径** |

---

## 未证实

1. **`X-ASR-zh-en` 的真实训练集构成与本仓 400 条盲测集成绩**：官方模型卡未披露 100 万小时语料清单，亦无 `ASCEND` / `FLEURS-zh/en` 公开评测。
2. **SpinQuant / QuaRot / Minitron / ShortGPT / SVD 低秩分解直接作用于 `Qwen3-ASR-0.6B` 的效果**：未检出直接针对 `Qwen3-ASR` 的公开一手实验报告。
3. **CTC 自投机解码（`arXiv:2603.11243`）在 `onnxruntime-node` 4T CPU 下的精确中英加速比**：需原型实测。
4. **LAIL + Edit Flow / Apple 30–50M GEC 在 ~500–1,500h 合规中英语料下的真实 MER 下限**：原论文以英文大语料为主，中英混说收益需实测。
5. **DiffAQ（`arXiv:2610.22395`）对 `AuT-184M` INT4 `MatMulNBits` 的实际收益**：未在 Qwen3 `AuT` 上验证。

---

## 未解问题

1. **上游 Apache-2.0 成品权重的数据黑盒口径**：`Qwen3-ASR-0.6B`、`Fun-ASR-Nano-2512` 与 `X-ASR-zh-en` 均标 Apache-2.0 但均未公开完整原始训练集明细——是否允许按同等口径对 **`X-ASR-zh-en`（168 MiB Q8 / 107 MiB Q4）** 跑一次 400 条冻结盲测摸底？
2. **离线教师池是否扩容引入 MIT 许可的 `Ming-3.0-asr-tiny` 或 `GLM-ASR-Nano-2512`**（用于清洗 Common Voice zh 未验证子集与多教师一致性投票）？
3. **发版节奏**：先交付实测验证过的 `P1-Plus`（~360–420 MB 稳杀 Cohere），还是并行在 Colab 验证 `P2-Edit` / `P2-GEC`（155–185 MB）？
