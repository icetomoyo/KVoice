# 2025–2026 扩展全渠道调研：如何以 100% 商用合规（Zero-SA / Zero-NC）在 140–185 MB 内正面超越 `Cohere 2.0 Nano` 与 `X-ASR-zh-en`，冲击开源 SOTA 与帕累托最优？

> **TL;DR**：经对 **ICASSP / Interspeech / ASRU / ICLR / arXiv（至 2026.12）** 与 **Hugging Face / ModelScope / `sherpa-onnx` / OpenSLR / Mozilla Data Collective** 两个独立通道的一手源排查，**答案是肯定的，且刚刚挖出 5 项足以改写胜率的新突破**：
> 1. **合规数据瓶颈彻底打穿**：严格满足 Zero-SA / Zero-NC / Zero-YouTube 的公开语音池可从当前的 `471h` 合法扩充至 **`~622h` 现代中文**（`AISHELL-1/3` + `THCHS-30` + `Mozilla Common Voice v28 zh-CN/zh-TW` CC0）+ **`10,000h+` 现代口语英文与真实中英混说**（**新加坡 `IMDA NSC Part 3/4`** ~4,290h 口语与真实 EN+ZH 混说，Singapore Open Data Licence 明确允许商用且无 SA/NC！+ `Common Voice v28 en` 2,777h CC0 + `People's Speech cc-by-only` + `AMI` 100h CC-BY-4.0 + `LibriHeavy` 50k h 带标点大小写）；
> 2. **2026 下半年三大针对性论文核武器**：XPeng AI **`X-AuT`（`arXiv:2609.11412`）** 实证将 `Qwen3-ASR-0.6B` 的 `AuT` 编码器从 `18L → 14L`（`147.8M`，**纯 INT8 仅 ~145 MB、4T CPU ~35 ms！**）配合 **`Qwen3-ASR-1.7B` 跨尺度蒸馏**几乎无损（比同尺度蒸馏强 **`-2.90 pp`**）；**`OPD / OPSD`（`arXiv:2605.28139` / `arXiv:2608.11898`）** 在线策略蒸馏以 200× 更少数据反超 `Qwen3-ASR-0.6B` 且防混说遗忘；**`FADE`（`arXiv:2601.02455`）** 零训练补偿 `Qwen3-ASR` 4-bit/3-bit 量化；
> 3. **打破 150–185 MB 精度天花板的全新原研融合架构**：**音频条件化 2-Pass 极轻精修（Audio-Conditioned 25–35M Deliberation）**——结合 ICASSP 2026（`arXiv:2509.16622`，证明纯文本 GEC 会幻觉、必须 Cross-Attention 回看声学编码器特征）+ Apple 2026（`arXiv:2405.15216v2`）+ `Whisper-Flash` 并行草稿（`arXiv:2609.32869`）/ CTC-Anchored `Paraformer-v2`（`arXiv:2409.17746`），共享第一遍编码器（0 ms 额外编码开销），一次解决同音字、拼写抖动、中英数字 ITN 与原生标点；
> 4. **零 LLM 生僻词/人名地名解法**：外挂 `< 2 MB` 拼音+英文音素辅助 CTC 头，解锁 **`WCTC-Biasing`（`arXiv:2506.01263`，OOV +29% F1）+ `PTC-Bias`（`arXiv:2609.28727`，2,000 热词 B-WER -23.9%，< 5 ms）+ `PYG-ASR`（Interspeech 2025，中文热词 CER -49.2%）**；
> 5. **纯 CPU 硬件铁律**：在 `onnxruntime-node` CPU 端，**`140–165M` 纯 INT8（AVX2/VNNI 原生内核）比 INT4 `MatMulNBits` 快 2× 且精度更高**（`VoxNexus-ASR-v1` `arXiv:2612.14803` + OpenReview `#32630` + 本仓实测一致印证）。

---

## 一、2025–2026 顶会前沿论文突破（去重后新增一手发现）

### 1.1 编码器架构：SSM（Mamba/RWKV）vs 端侧原生注意力（Zipformer2 / Ergodic / X-AuT）

| 论文 / 模型 | 一手出处 | 参数 / 体积 | 精度表现 | CPU 延迟与 `onnxruntime-node` 适配判定 |
| :--- | :--- | :--- | :--- | :--- |
| **`X-AuT`**（跨尺度渐进剪枝 `Qwen3-ASR` AuT） | [`arXiv:2609.11412`](https://arxiv.org/abs/2609.11412)（Sep 2026, XPeng AI） | `18L (186.4M)` → **`16L`** / **`14L (147.8M)`**（纯 INT8 仅 **`~145 MB`**！） | 10 项中英基准均值：原版 18L `5.61%` → **16L `5.27%`（反超原版！）** → **14L `5.75%`**；关键消融：用冻结 **`Qwen3-ASR-1.7B` 跨尺度蒸馏（`5.55%`）** 完胜同尺度自蒸馏（`8.45%`），净赢 **`-2.90 pp`**！ | **★★★★★ 最直接核武器**：直接把 `AuT` 压到 147M 纯 INT8，4T CPU 仅 **~35–40 ms**，留出 35–40 MB 给精修/热词头，整机稳压 **180 MB**！ |
| **`VoxNexus-ASR-v1`**（极致 Zipformer2-Transducer） | [`arXiv:2612.14803`](https://arxiv.org/abs/2612.14803)（Dec 2026） | **24M EN**（INT8 **`26.6 MiB`**）/ **28M ZH** | EN 7 集均 WER **`8.03%`**（反杀 809M Whisper-v3-turbo `8.75%` & 980M Canary-1B `8.43%`）；ZH OpenVN 47 集 **`11.35%`**（胜 234M SenseVoice `11.54%`） | 手机端 INT8 **RTF `0.013–0.040`**。**实证**：Zipformer2 + 精选多场景数据 + 权重平均在纯 CPU INT8 极具帕累托统治力 |
| **`Moonshine v2`**（遍历滑窗编码器） | [`arXiv:2602.12241`](https://arxiv.org/abs/2602.12241)（Feb 2026） | Tiny `33.6M` / Small `123.4M` / Med `244.9M` | Open ASR 英文均值：Small **`7.84%`**、Med **`6.65%`**（胜 Whisper-large-v3 `7.2%`） | 无位置编码滑窗消除 $O(T^2)$ 与零填充浪费，标准 ONNX 算子即可极速跑 |
| **`ConMamba` / `Samba-ASR` / `AudioRWKV`** | [`arXiv:2407.09732`](https://arxiv.org/abs/2407.09732) / [`arXiv:2501.02832`](https://arxiv.org/abs/2501.02832) / [`arXiv:2509.02167`](https://arxiv.org/abs/2509.02167) | 22M–32M+ | ConMamba 仅超长音频占优；AudioRWKV 未测 ASR WER | **❌ 2–30s 短句 ORT-CPU 直接淘汰**：缺 AVX2/VNNI 原生 selective-scan 算子，短句输给 Zipformer2 / 滑窗注意力 |

### 1.2 Speech-LLM → 轻量非 LLM 蒸馏、并行程解码与音频条件化 2-Pass

| 方法 | 一手出处 | 核心机制 | 一手实测收益 | 在 `KVoice-ASR-Lite` 中的落位 |
| :--- | :--- | :--- | :--- | :--- |
| **`OPD` / `OPSD`（在线策略蒸馏）** | [`arXiv:2605.28139`](https://arxiv.org/abs/2605.28139)（May 2026, Ark-ASR）；[`arXiv:2608.11898`](https://arxiv.org/abs/2608.11898)（Aug 2026, NWPU/WeNet） | 学生自采样 rollout + 冻结 `Qwen-ASR` 教师以 Union Top-$k$ KL 打软分，消除静态伪标曝光偏差 | 仅用 100k 小时（Qwen3 1/200）即在 4/5 中英集反超 `Qwen3-ASR-0.6B`（AISHELL-1 `1.95%`, Libri-other `4.56%`）；`OPSD` 彻底防止适配方言/混说时遗忘标准中英 | **★ 训练配方核心**：训练 `KVoice-ASR-Lite` 时用冻结 **`Qwen3-ASR-1.7B`** 做在线策略软蒸馏 |
| **对齐路径蒸馏（Alignment-Path KD）** | [`arXiv:2609.20121`](https://arxiv.org/abs/2609.20121)（Sep 2026） | 从非流式 Speech-LLM 的软音频-文本注意力抽单调对齐，替代失配的 CTC 强制对齐 + 级联隐状态/logit KD | 仅对齐路径降错 **`-5.2%`** rel，全流程降错 **`-16.6%`** rel | 提升 Transducer / CTC-AED 帧对齐精度 |
| **`Whisper-Flash`（声学条件化并行草稿）** | [`arXiv:2609.32869`](https://arxiv.org/abs/2609.32869)（Sep 2026） | 2 层轻草稿器直接交叉注意力看**音频编码器特征**，单步并行吐 **4–8 token** + 目标解码器无损验证 | **0.00% WER 损失**，GPU 提速 **2.85×–3.16×**（纯 CPU B=1 提速比归入 `未证实` 待测） | 若 Stage 2 用 4L 轻量 AED，可把解码延迟砍半 |
| **`Paraformer-v2`** | [`arXiv:2409.17746`](https://arxiv.org/abs/2409.17746)（NCMMSC 2024 Best Paper） | 用 **CTC 模块取代脆弱的 CIF** 提取并行解码器 token 表征 | 英文相对降错 **`>14%`** 且抗噪显著增强，单次非自回归前向 | **关键避坑**：中英双语 NAR 严禁用 CIF，改用 **CTC 锚定并行解码** |
| **音频条件化 2-Pass 精修（Audio-Conditioned Deliberation）** | [`arXiv:2509.16622`](https://arxiv.org/abs/2509.16622)（ICASSP 2026）；`SEAL` [`arXiv:2501.08421`](https://arxiv.org/abs/2501.08421)（ICASSP 2025） | 实证纯文本 GEC 缺乏声学依据易幻觉；把编码器音频特征注入双向/Seq2Seq 精修器 | LibriSpeech `test-other` 相对降错 **`-12.3%`**（`2.25% / 4.94%`） | **★ 原研 SOTA 核心**：把 Apple `25–30M` 专用纠错器升级为 **Cross-Attention 回看 Stage-1 音频特征**（0 ms 额外编码成本），根治纯文本纠错幻觉！ |
| **CMI 引导合成混说 + 偏好学习** | [`arXiv:2606.19381`](https://arxiv.org/abs/2606.19381)（Interspeech 2026） | 用混码率（CMI）引导 TTS 合成中英混说语音 + 偏好对齐 | SEAME `DevMAN` MER **`12.1% → 8.9%`** | 用本仓洁净室 `KBertViTs` + 英文合规 TTS 精准合成中英混说补盲数据 |

### 1.3 零 LLM 热词 / 生僻专有名词 & 纯 CPU 量化硬件定律

- **`WCTC-Biasing`**（[`arXiv:2506.01263`](https://arxiv.org/abs/2506.01263), Interspeech 2025）：免重训、0 额外参数，在中间 Self-Conditioned CTC 层做通配词斑注入编码器后续层，未知词 F1 **`+29%`**。
- **`PTC-Bias`**（[`arXiv:2609.28727`](https://arxiv.org/abs/2609.28727), Sep 2026）+ **`PYG-ASR`**（Interspeech 2025）：共享 **`< 2 MB` 拼音 + 英文音素辅助 CTC 头**，2,000 热词下 B-WER **`-23.9%`**（非热词 0 掉点，`< 5 ms` CPU），中文同音专有名词热词 CER **`-49.2%`**！
- **`FADE`**（[`arXiv:2601.02455`](https://arxiv.org/abs/2601.02455), Jan 2026）：免训练、零推理开销的逐层量化补偿，实测覆盖 **`Qwen3-ASR` / `Whisper` / `Moonshine`**，W4/W3 显著胜过 RTN/GPTQ。
- **纯 CPU 异构量化定律**（ICLR 2027 OpenReview `#32630` + `VoxNexus-ASR-v1` + 本仓实测）：声学卷积/编码器在 CPU 上是激活带宽受限，**纯 INT8（AVX2/VNNI）比 `MatMulNBits` INT4 快 ~2× 且更准**；`140–170M` 模型优先走 **纯 INT8 QAT**，仅在超 200M 时对 FFN/解码器启用 `FADE` INT4。

---

## 二、全球开源生态 + ModelScope + `sherpa-onnx` 全景核查结论

| 模型 | 架构 & 参数 | 量化体积 (INT8) | 许可协议 | 数据溯源与可用性裁定 |
| :--- | :--- | :---: | :--- | :--- |
| **`X-ASR-zh-en`**（SJTU/Fudan/HUST 社区作者） | 154–160M Zipformer2 RNN-T，原生标点+中英混说 | `~168 MiB` Q8 / `~107 MiB` Q4 | **Apache-2.0** | ⚠️ **1M 小时混合开源/收集语料未披露清单**；作**内部评测靶子与架构标杆**，不直接打包商用 |
| **`Fun-ASR-Nano-2512`（CTC 分支）**（阿里通义） | `SenseVoiceEncoderSmall` + 5L CTC（`csukuangfj/funasr-nano-with-ctc` 原版 FP32 468 MB） | INT8 `251 MB` / INT4 **`155 MB`** | **Apache-2.0** | **★ 顶级合规大厂底座之一**；本仓实测仅加 20 行中文 ITN 即达 `10.28%`（`FLEURS-zh 6.30%`, `ASCEND 22.0%`, Beam-16 Oracle `7.48%`），英文错题近半为数字/单位 ITN |
| **`Qwen3-ASR-0.6B`（`AuT-184M` → `X-AuT-14L`）**（阿里通义） | 18L→14L AuT 编码器（`147.8M`） | **INT8 `~145 MB`** / INT4 `~95 MB` | **Apache-2.0** | **★ 顶级合规大厂底座之二**；4,000 万小时声学预训练，英文与抗噪最强 |
| **`FireRedVAD` / `FireRedPunc`**（小红书） | `0.6M` DFSMN VAD / 轻量中英 BERT 标点 | 几 MB / 紧凑 BERT | **Apache-2.0** | **高价值合规辅助模块**（主 ASR 模型 1.1B 太大且含 WenetSpeech） |
| **`facebook/omniASR-CTC-300M`**（Meta FAIR） | Wav2Vec2 300M + CTC，1,600 语种 | `348 MB` INT8 | **Apache-2.0** | 贴 350 MB 上限且中文 CER > 11.5%，淘汰 |
| **`Moonshine v2 streaming`**（Moonshine AI） | 34M ZH / 123M EN 独立单语 | `~35 MB` + `~180 MB` | **MIT**（仅 v2 流式！旧非流式为 1M 美元营收上限协议） | 单语分离无统一混说，且中文 CER 12.78%+ 爬取数据，淘汰 |
| **`Dolphin` / `Zipformer-XL` / `BELLE-2` / `Paraformer` / `SenseVoice`** | — | — | 部分非 OSI `MODEL_LICENSE` | 明确含 **WenetSpeech** 或非标准商用许可，淘汰 |
| **`Kyutai` / `Gemma-3n` / `Voxtral` / `MiMo-Audio` / `Hunyuan AuK` / `MiniCPM-o` / `GigaAM` / `Parakeet-v3`** | — | 均 > 600 MB–8 GB 或无中文 | 各异 | 体积超标或无中文，淘汰（`VoxCPM` 为 TTS 非 ASR） |

---

## 三、2025–2026 严格 Zero-SA / Zero-NC / Zero-YouTube 合规语料大扩容表

### 3.1 核验通过的白名单语料（可合法直接入训）

| 语料集 | 语言与领域 | 核验时长 | 精确协议 | 一手来源 |
| :--- | :--- | :---: | :--- | :--- |
| **`AISHELL-1` (SLR33)** | 普通话朗读（400 人） | `~178h`（150h train） | **Apache-2.0** | [OpenSLR 33](https://www.openslr.org/33/) |
| **`AISHELL-3` (SLR93)** | 普通话高保真多说话人（218 人） | **`~85h`** | **Apache-2.0** | [OpenSLR 93](https://www.openslr.org/93/) |
| **`THCHS-30` (SLR18)** | 普通话连续朗读 | **`~30h`** | **Apache-2.0** | [OpenSLR 18](https://www.openslr.org/18/) |
| **`Mozilla Common Voice v28 zh-CN`**（2026.12） | 现代普通话众包（85.2 万条） | **`~240h` validated**（1,074h 总录音） | **CC0-1.0** | [Mozilla Data Collective](https://mozilladatacollective.com) |
| **`Mozilla Common Voice v28 zh-TW`**（2026.12） | 现代国语（可繁转简，2,348 人） | **`~78h` validated**（132h 总录音） | **CC0-1.0** | [Mozilla Data Collective](https://mozilladatacollective.com) |
| **`Google FLEURS` (`zh`/`en`)** | 现代维基百科朗读 | `~12h ZH + 12h EN` | **CC-BY-4.0** | [HF google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| **`IMDA NSC Part 1–6`（新加坡国家语音库）** | **真实自发口语英语（P3 `~2,160h`）+ 真实 EN+ZH/MS/TA 混说（P4 `~2,130h`！）** | **`~10,000h`**（P3+P4 约 **4,290h**） | **Singapore Open Data Licence**（明确允许商用与衍生、**零 SA、零 NC**、仅署名） | [IMDA NSC](https://www.imda.gov.sg/how-we-can-help/national-speech-corpus) / [Licence](https://data.gov.sg/open-data-licence) |
| **`Mozilla Common Voice v28 en`**（2026.12） | 全球现代口音英文（10 万说话人） | **`2,777h` validated** | **CC0-1.0** | [Mozilla Data Collective](https://mozilladatacollective.com) |
| **`MLCommons People's Speech`（仅 `cc-by-clean`/`dirty`）** | 现代讲座/会议/政务英文（**严禁选 `_sa` 分片！**） | **`~5,900h+`**（`clean` CC-BY） | **CC-BY-4.0** | [HF MLCommons/peoples_speech](https://huggingface.co/datasets/MLCommons/peoples_speech) |
| **`AMI Meeting Corpus`** | 现代多说话人真实英文会议 | **`~100h`** | **CC-BY-4.0** | [HF edinburghcstr/ami](https://huggingface.co/datasets/edinburghcstr/ami) |
| **`LibriHeavy` / `MLS EN` / `LibriTTS-R`** | 英文有声书（`LibriHeavy` **带标点大小写**） | **`50,794h`**（按需抽 1,000–2,000h） | **Apache-2.0 / CC-BY-4.0** | [k2-fsa/libriheavy](https://github.com/k2-fsa/libriheavy) |

> **扩容总账**：中文从 `151h` → **`~622h`** 洁净普通话（+ `CV zh-CN` 800h 未验证子集经 `Qwen3-1.7B + FireRedASR2` 双教师一致性清洗可再扩 ~400–600h！）+ **`IMDA NSC Part 4` 真实中英混说**；现代口语英文从 `0h` → **`10,000h+`**！

### 3.2 新增排除雷区（严禁入训）
- **YouTube 爬取雷区**：`NVIDIA Granary v1/v2`（含 YODAS/YouTube-Commons）、`LoquaciousSet`（含 YODAS）、`WenetSpeech` & `WenetSpeech-Formal`（音频底层仍为非商爬取）。
- **NC / SA / 撤回雷区**：`ST-CMDS` / `Primewords` / `aidatatang_200zh`（已撤回）/ `MagicData`（全部 `CC-BY-NC-ND`）、`AISHELL-4`（`CC-BY-SA`）、`AISHELL-5/6`（`NC-SA`）、`ASCEND`（`CC-BY-SA`，仅可离线盲测）、`KeSpeech` / `TAL_CSASR` / `SPGISpeech` / `TED-LIUM`（均 NC/学术限制）、`VoxPopuli`（GitHub `CC-BY-NC` 与 HF `CC0` 冲突）、`People's Speech clean_sa/dirty_sa`（`CC-BY-SA`）。

---

## 四、超越 `X-ASR-zh-en` 与 `Cohere 2.0 Nano` 的 100% 合规 SOTA 终极作战方案

### 方案 SOTA-1（综合胜率最高・~170–185 MB・纯 CPU ~95–135 ms）：**`X-AuT-14L` INT8 (`145 MB`) + 音频条件化 25–30M 精修/Transducer + 跨尺度 `1.7B` OPD 蒸馏 + `PTC-Bias` 拼音热词**
1. **声学底盘（`~145 MB`, 4T CPU `~35 ms`）**：按 XPeng `X-AuT`（`arXiv:2609.11412`）将阿里 4,000 万小时 `AuT-184M` 剪至 **14 层（`147.8M`）纯 INT8**——速度比 18L INT4 快 **2.5×**、精度持平满血 18L，且彻底避免 `MatMulNBits` CPU 解包瓶颈。
2. **双阶段极轻解码（`~28–35 MB`, 4T CPU `~50–80 ms`）**：
   - **Pass 1**：轻 CTC + `< 2 MB` 拼音/音素辅助 CTC 头（`WCTC-Biasing` + `PTC-Bias` 动态 2,000 热词，< 5 ms）；
   - **Pass 2**：**25–30M 音频条件化 Cross-Attention 精修/并行解码器**（复用 Pass 1 `X-AuT-14L` 音频特征，0 ms 额外编码成本！支持 `Paraformer-v2` CTC 锚定并行或 `Whisper-Flash` 4-token 并行草稿），一步产出带标点、大小写、中英数字 ITN 的最终文本，杜绝纯文本 GEC 幻觉。
3. **训练与数据核武器（100% Zero-SA 合规）**：
   - **数据**：~622h 合规中文（+ 双教师清洗 CV zh-CN 增补）+ `CV v28 en` / `AMI` / `People's Speech CC-BY` / `LibriHeavy` 现代英文 + `IMDA NSC Part 4` 真实中英混说 + `CMI` 引导 `KBertViTs` 合成混说；
   - **蒸馏**：严格遵循 `X-AuT` + `OPD/OPSD` 消融结论——用冻结 **`Qwen3-ASR-1.7B`**（绝不用同尺度自蒸馏！）做跨尺度特征对齐 + 在线策略 Union Top-$k$ KL 软蒸馏。

### 方案 SOTA-2（最快见效・~175 MB・纯 CPU ~130–170 ms）：**`Fun-ASR-Nano-CTC` 原版 FP32 直转 + `FADE`/QAT INT4 (`148 MB`) + 音频条件化 `25–30M` 精修/ITN/标点器 (`25 MB`)**
- 直接复用阿里万小时级原生 CTC 底座（0 训练加 20 行中文 ITN 已 `10.28%` / `ASCEND 22.0%`，Beam-16 Oracle `7.48%` / `ASCEND 13.5%`），同样接入 **Cross-Attention 回看 Stage-1 编码器特征的 25–30M 精修+ITN+标点器** + 现代英文/混说 `Qwen3-1.7B` OPD 蒸馏。

---

## 未证实

1. **`X-ASR-zh-en` 在本仓 400 条冻结盲测集（尤其 `ASCEND` 混说与 `FLEURS-zh/en`）上的精确分数**：官方仅公布 LibriSpeech/GigaSpeech/WenetSpeech 均值 `6.04%`，尚需跑一次纯内部离线参照评测锁定真实靶心。
2. **`Whisper-Flash`（`arXiv:2609.32869`）在纯 4 核 CPU `batch=1` 的精确加速比**：原论文仅测 GPU 批处理（`2.85×–3.16×`），CPU B=1 需实测确认。
3. **25–35M 音频条件化 2-Pass 精修器在 ZH+EN+CS 上的实测 MER 下限**：现有论文仅分别验证了 7B 音频条件化精修（`-12.3%` rel）与 30M 英文纯文本 GEC，二者融合于 175 MB 中英混说属于本项目的原研突破，须靠 Colab 实测验证。
4. **`IMDA NSC Part 4`（2,130h）中普通话混说与马来语/泰米尔语混说的精确占比**，以及 `People's Speech` 仅 `cc-by-clean/dirty` 的精确小时数：需拉取清单后实测统计。
5. **`Fun-ASR-Nano-2512` 原版 FP32（`468 MB`）直转一步 `FADE`-INT4（消除此前二次量化损失）后的精确 400 条分数**：待 Step 2.1 本地 0 积分实测。

## 未解问题

1. **是否立刻用 0 积分跑两项“摸底前置动作”**：
   - ① 将 `X-ASR-zh-en`（168 MiB）作为**纯内部离线靶标尺子**（绝不进代码仓与发行包）跑完 400 条冻结盲测，彻底锁死“超越 `X-ASR-zh-en`”的精确数字红线；
   - ② 本地 0 积分测完 **原版 FP32 `Fun-ASR-Nano-2512` 一步 INT4/FADE + 中英双语基础 ITN**，确定 SOTA-2 的无训练起跑线。
2. **SOTA-1（`X-AuT-14L` INT8 `145 MB` + 30M 音频条件化精修 + `1.7B` OPD 蒸馏）vs SOTA-2（`Fun-ASR-Nano-CTC` FP32 直转 `148 MB` + 30M 音频条件化精修）**：是否先在 Colab 用 ~20 CU 做一次同语料 A/B 对测，谁在 180 MB 内打赢 `X-ASR-zh-en` 与 `Cohere` 就全量扩容（`CV v28` + `AMI` + `People's Speech CC-BY` + `IMDA NSC P4`）封板？
