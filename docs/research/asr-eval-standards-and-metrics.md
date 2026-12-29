# 业界 ASR 评测指标、基准数据集、文本归一化与训练期验证实践调研（2024–2026）及 KVoice 差距对标

> **TL;DR**：2024–2026 年主流 ASR 评测（HF Open ASR Leaderboard、SpeechColab、Qwen3-ASR、FunASR/SenseVoice、k2-fsa/icefall、NVIDIA NeMo）已形成明确共识：**准确率采用多维度指标（英语 WER / 中文 CER / 中英混说 MER + 实体召回 + 幻觉率 IER/5-Dup），跨数据集采用 Macro-Average（等权均值），效率采用语料级 RTFx（越高越好）与流式 TTFT，打分前强制执行语言感知文本归一化（数字 TN/ITN、简繁转换、缩写折叠、英文缩略词展开、口语填充词与非语音标签过滤），并在训练期用廉价的 `val_loss` / 按时长分桶单次 `greedy` 与离线 `beam search` 解耦以节省算力**。对标实测表明，KVoice 现有的 `eval/kbot-nearfield-bench/score_asr.py` 在混说切分、术语召回与静音幻觉检测上思路先进，但因**完全缺失 TN/ITN、英文缩略词/缩写归一、填充词及 `[UNK]` 过滤**，在 `eval_frozen/eval.jsonl`（400 条）上引入了 **0.9%–1.4%** 的「归一化噪声罚分」（且**系统性歧视无 ITN 的轻量声学模型**），同时 `train_aut_rnnt.py` 在训练循环中同步跑 3 轮全量解码（含不参与选模的 `beam_size=4`）造成了明显的 GPU 算力浪费。

---

## 1. 英文与多语种通用基准：Hugging Face Open ASR Leaderboard 与 Whisper 规范

### 1.1 基准数据集演进（2024–2026）

- **2024–2025 经典 8 集（Short-Form English）**：Open ASR Leaderboard 论文报告了 3 大赛道共 11 个数据集，其中英文短音频主榜包含 **LibriSpeech (`clean` 5.4h / `other` 5.1h)**、**AMI (9h)**、**Earnings22 (5h 短切片子集)**、**GigaSpeech (40h)**、**SPGISpeech (100h)**、**TED-LIUM v3 (3h)**、**VoxPopuli (5h)**；长音频赛道（>30s）包含 **Earnings21 (39h)**、**Earnings22 (119h)**、**TED-LIUM v3**；多语种赛道包含 **FLEURS**、**MLS**、**CoVoST-2**（[Open ASR Leaderboard Paper, arXiv:2510.06961, Table 1 & §2.1](https://arxiv.org/html/2510.06961v1)）。
- **2026 主榜升级与防过拟合/清洗机制**：至 2026 年，官方仓库将默认英文短音频集 `DEFAULT_ENGLISH_DATASET_CONFIGS` 更新为 9 个带版本锚定（Pinned Git SHA）的数据集：`ami_cleaned`、`gigaspeech_cleaned`、`voxpopuli_cleaned_aa`、`earnings22_cleaned_aa_chunked`（会话级拼接打分）、`spgispeech`、`urgent2024` / `urgent2024_clean`（强噪声/增强评测）、`monsoon_en_in`（印度口音）以及 **`voice_code_bench`**（300 条职场录音，以独立指标 **CTEM — Canonical Token/Entity Match** 评测专有名词/代码实体恢复率）（[huggingface/open_asr_leaderboard `scripts/submit_utils.sh`](https://github.com/huggingface/open_asr_leaderboard/blob/main/scripts/submit_utils.sh); [huggingface/open_asr_leaderboard `README.md`](https://github.com/huggingface/open_asr_leaderboard/blob/main/README.md)）。
- **多语种中文接入**：Open ASR Leaderboard 多语种赛道中，中文评测采用 **FLEURS (`zh`)** 与 **AISHELL-1**，并明确通过 `CER_LANGUAGES = {"zh", "ko"}` 切换为字符错误率 **CER**（按 Unicode 字素 `\X` 切分）（[huggingface/open_asr_leaderboard `scripts/submit_utils.sh`](https://github.com/huggingface/open_asr_leaderboard/blob/main/scripts/submit_utils.sh); [`normalizer/eval_utils.py`](https://github.com/huggingface/open_asr_leaderboard/blob/main/normalizer/eval_utils.py)）。

### 1.2 核心效率指标：RTFx（Inverse Real-Time Factor）

- Open ASR Leaderboard 与 NVIDIA NeMo 均采用语料级 **RTFx** 作为推理吞吐主指标（越大越快）：
  $$\text{RTFx} = \frac{\sum \text{Audio Duration (s)}}{\sum \text{Transcription Time (s)}}$$
  代码实现直接对全数据集总音频时长除以总转写耗时（[arXiv:2510.06961 §2.3 Eq.(1)](https://arxiv.org/html/2510.06961v1); [huggingface/open_asr_leaderboard `transformers/run_eval.py:L592`](https://github.com/huggingface/open_asr_leaderboard/blob/main/transformers/run_eval.py); [NVIDIA/NeMo `examples/asr/transcribe_speech.py:L81`](https://github.com/NVIDIA/NeMo/blob/main/examples/asr/transcribe_speech.py)）。
- 论文明确指出单一 WER 不足：Conformer+LLM 解码器在英文 WER 上最优但速度慢，而 CTC / TDT（Token-and-Duration Transducer，如 NVIDIA Parakeet-TDT）在 RTFx 上具备数量级优势（[arXiv:2510.06961 Abstract](https://arxiv.org/html/2510.06961v1)）。

### 1.3 英文与通用文本归一化标准（Whisper → HF Leaderboard 增强版）

- **OpenAI Whisper 原始归一化器**：
  - `BasicTextNormalizer`（[openai/whisper `whisper/normalizers/basic.py`](https://github.com/openai/whisper/blob/main/whisper/normalizers/basic.py)）：小写化 → 删除 `[...]` / `<...>` / `(...)` 内文本 → NFKC（或 NFKD + `ADDITIONAL_DIACRITICS` 去变音符号，如 `é→e`, `æ→ae`, `ß→ss`）→ 符号/标点替换为空格 → 可选 `split_letters` 按 `\X` 拆字。
  - `EnglishTextNormalizer`（[openai/whisper `whisper/normalizers/english.py:L467-552`](https://github.com/openai/whisper/blob/main/whisper/normalizers/english.py)）：
    1. 去除基础填充词 `\b(hmm|mm|mhm|mmm|uh|um)\b`（L469）；
    2. 展开英文缩略词与称谓（`won't -> will not`, `can't -> can not`, `n't -> not`, `'s -> is`, `'re -> are`, `mr -> mister` 等）；
    3. `EnglishNumberNormalizer`（L12–450）：将英文口语数字、序数词、货币统一转为阿拉伯数字（如 `$20 million -> $20000000`, `one oh one -> 101`）；
    4. `EnglishSpellingNormalizer`（L452–465）：英式拼写统一映射为美式拼写（`english.json`）。
- **HF Open ASR Leaderboard 2025–2026 关键扩展**（[huggingface/open_asr_leaderboard `normalizer/normalizer.py`](https://github.com/huggingface/open_asr_leaderboard/blob/main/normalizer/normalizer.py)）：
  - **白名单式非语音标签过滤 `_NON_SPEECH_TAGS`（L48–109）**：仅剥离明确的非语音/标注标签（`[laughter]`, `[applause]`, `[music]`, `[unk]`, `<spk:0>`, `[inaudible]` 等），避免盲删括号误伤正文。
  - **拉长填充词正则（L702–723）**：用正则覆盖任意拖音变体（`u+h+m*`, `u+m+h*`, `h+m+`, `e+r+m*`, `a+h+m*` 等）。
  - **`EnglishAcronymNormalizer`（L637–673）**：将连续单字母/数字序列折叠为缩写词（`"b b c" -> "bbc"`, `"5 g" -> "5g"`）；当序列含常见词 `"a"` 或 `"i"` 时要求长度 ≥3，避免误伤 `"a big cat"`。
  - **`EnglishNameNormalizer`（L676–688）与 `english_compound_normalizer`**：统一常见人名拼写变体与复合词分合写（如 `e-mail` / `email`）。
  - **新增 `ChineseTextNormalizer`**（[`normalizer/chinese_normalizer.py`](https://github.com/huggingface/open_asr_leaderboard/blob/main/normalizer/chinese_normalizer.py)）：拆分分数符号 → NFKC → **OpenCC `t2s`（繁转简）** → 小写 → 去 `[]`/`<>` 标签 → 去除汉字相邻空格 → 调用 **`wetext` `Normalizer(lang="zh", operator="tn")`** 将阿拉伯数字转为中文数字（`2007年 -> 二零零七年`，并将 `〇 -> 零`）→ 去标点符号。

---

## 2. 中文与双语 ASR 评测标准：SpeechColab、WeNet、FunASR/SenseVoice 与 Qwen3-ASR

### 2.1 SpeechColab / SpeechIO Leaderboard（中文工业界基准）

- **数据集体系（TestSet Zoo）**：同时涵盖学术集（`AISHELL-1 test`、`AISHELL-2 iOS/Android/Mic`、`AliMeeting near/far-field`、`LibriSpeech`、`TED-LIUM3`、`GigaSpeech`、`VoxPopuli`、`CommonVoice`）与多场景专业标注集 `SPEECHIO_ASR_ZH*`（覆盖新闻、播客、影视、会议、口音等）（[SpeechColab/Leaderboard `README.md`](https://github.com/SpeechColab/Leaderboard/blob/master/README.md)）。
- **中文归一化流水线 `utils/textnorm_zh.py`**（[SpeechColab/Leaderboard `utils/benchmark.sh`](https://github.com/SpeechColab/Leaderboard/blob/master/utils/benchmark.sh); [`utils/textnorm_zh.py`](https://github.com/SpeechColab/Leaderboard/blob/master/utils/textnorm_zh.py)）：
  - 官方打分脚本对中文 REF 与 HYP 统一执行：`--to_upper --to_banjiao --remove_fillers --remove_erhua`（对输出繁体的模型如 Whisper 额外启用 `--cc_mode=t2s`）。
  - **全角转半角**（`QJ2BJ_TRANSFORM`）、**繁转简**（OpenCC）、**去中文填充词** `FILLER_CHARS = ['呃', '啊']`（L39）、**去儿化音**（带词表白名单 `ER_WHITELIST` 保护 `儿子/儿童/女儿/婴儿` 等实词，L41–45）、**中文非标准词归一化 `normalize_nsw()`**（L936，将阿拉伯数字/日期/金额/分数等转为标准中文口语汉字）、去中英文标点。

### 2.2 WeNet `tools/compute-wer.py`（中英混说打分事实标准）

- **混合粒度切分 `characterize()`**（[wenet-e2e/wenet `tools/compute-wer.py:L17-48`](https://github.com/wenet-e2e/wenet/blob/main/tools/compute-wer.py)）：启用 `--char=1` 时，利用 Unicode 类别 `Lo`（Letter, other，覆盖 CJK 汉字）将每个汉字拆为单 token，同时保持连续 ASCII/拉丁字母与数字作为整体单词 token——天然等价于中英混说 **MER** 切分。
- **内置标签与忽略词机制 `normalize()`**（L78–96）：自动剥离 `<...>` 尖括号标签（`stripoff_tags`），支持 `--ignore_words` 忽略指定填充词或 `<unk>`，以及 `--split` 词拆分映射。

### 2.3 FunASR / SenseVoice（阿里生态）

- **富文本后处理与缩写合并**：SenseVoice 原始输出含语种/情绪/事件标签（如 `<|en|><|NEUTRAL|><|Speech|>`），官方要求评测前先调用 `rich_transcription_postprocess`；其内部 `abbr_dispose()` 自动将空格分隔的单字母序列合并为大写缩写（如 `e c e` → `ECE`）（[FunAudioLLM/SenseVoice `README.md`](https://github.com/FunAudioLLM/SenseVoice/blob/main/README.md); [modelscope/FunASR `funasr/utils/postprocess_utils.py:L73-135`](https://github.com/modelscope/FunASR/blob/main/funasr/utils/postprocess_utils.py)）。
- **双语混合归一化脚本 `whisper_mix_normalize.py`**（[modelscope/FunASR `examples/industrial_data_pretraining/fun_asr_nano/tools/whisper_mix_normalize.py`](https://github.com/modelscope/FunASR/blob/main/examples/industrial_data_pretraining/fun_asr_nano/tools/whisper_mix_normalize.py)）：按片段自动判别 `en` / `chn_en` / 其他语种，对纯英文段套用 Whisper `EnglishTextNormalizer`，对中英混说段依次执行 `english_normalizer` → `cn_tn.normalize_nsw` → `cn_itn.all_convert` → `zhconv("zh-cn")` 繁转简，再送入 `compute-wer` 计算最终错误率。

### 2.4 Qwen3-ASR（2026 LALM 范式 SOTA）

- **评测协议**（[Qwen3-ASR Technical Report, arXiv:2601.21337 §4.1–4.2](https://arxiv.org/html/2601.21337v1); [QwenLM/Qwen3-ASR `README.md#evaluation`](https://github.com/QwenLM/Qwen3-ASR/blob/main/README.md#evaluation)）：
  - **解码方式**：全量基准统一使用 **greedy search**（`bfloat16`，`max_new_tokens=1024`，不传语种提示强制模型自动 LID）。
  - **四维测试矩阵**：(1) 公开集（英文 LibriSpeech clean/other、GigaSpeech、CV-en、FLEURS-en、MLS-en、TED-LIUM、VoxPopuli；中文 WenetSpeech `test_net`/`test_meeting`、AISHELL、FLEURS-zh、CV-zh 及多方言集）；(2) 内部鲁棒压力集（作者明确指出*当前主流开源测试集已触及标注误差上限*，故增设极低信噪比、老人/儿童语音、绕口令/非流利重复、16 种英语口音、22 种汉语方言、多说话人对话）；(3) 30 语种多语评测与 LID 准确率；(4) 整首长音频歌唱识别。
  - **聚合方式与延迟指标**：词分隔语种报 **WER**，字基语种（中文、粤语、韩语）报 **CER**；跨数据集/跨语种汇总明确采用 **Macro-Average（无权均值）** 而非按 token 数加权的微平均（[arXiv:2601.21337 §4.1](https://arxiv.org/html/2601.21337v1)）。时间戳用 **AAS（Accumulated Average Shift）**，在线效率额外报告 **TTFT（Time-to-First-Token，如 0.6B 为 92ms）** 与高并发吞吐（128 并发下 2,000s 音频/秒）（[arXiv:2601.21337 Abstract](https://arxiv.org/html/2601.21337v1)）。

---

## 3. 中英混说（Code-Switching）评测规范：ASCEND 与 SEAME

### 3.1 MER 计算定义与双流诊断

- **Mixed Error Rate (MER)**：学术与工业界通用定义为将**中文按字（character）、英文按词（word）**统一到同一 token 序列计算 Levenshtein 编辑距离：$\text{MER} = \frac{S + D + I}{N_{\text{zh\_chars}} + N_{\text{en\_words}}}$（[ASCEND Paper, Lovenia et al., LREC 2022 / arXiv:2112.06223](https://arxiv.org/abs/2112.06223)）。
- **语言分流诊断（SEAME 标准做法）**：ESPnet 的 SEAME 评测脚本 `egs2/seame/asr1/local/score.sh` 在输出整体 MER 之外，通过 `split_lang_trn.py` 将参考与假设拆分为纯中文流与纯英文流，分别用 `sclite -e utf-8 -c NOASCII` 计算 **Mandarin CER** 与 **English WER**，并在 `devman`（中文主导）与 `devsge`（英文主导）两个测试集上分报（[espnet/espnet `egs2/seame/asr1/local/score.sh`](https://github.com/espnet/espnet/blob/master/egs2/seame/asr1/local/score.sh); [`run.sh`](https://github.com/espnet/espnet/blob/master/egs2/seame/asr1/run.sh)）。

### 3.2 口语填充词、非语音标签、`[UNK]` 与空格缩写处理

- **SEAME 官方预处理**（[espnet/espnet `egs2/seame/asr1/local/preprocess.py`](https://github.com/espnet/espnet/blob/master/egs2/seame/asr1/local/preprocess.py); [`local/data.sh`](https://github.com/espnet/espnet/blob/master/egs2/seame/asr1/local/data.sh)）：
  - 将副语言/噪声标签（`(ppl)`, `(ppc)`, `(ppb)`, `(ppo)`, `<v-noise>`）归一化为 `<noise>` 并在 `text.rm.noise` 中移除；将 `<unl>`/`< unk >` 统一为 `<unk>`；删除中英文标点，将全角英文字母与带重音字符（如 `é→e`）转 ASCII 小写；在每个汉字两侧插空格。
- **ASCEND 语料特性**（[arXiv:2112.06223](https://arxiv.org/abs/2112.06223)）：~10.62 小时香港双语者自发多轮对话，包含高频口语填充词（`呃`、`嗯`、`uh`、`um`）、单字母拼读缩写（`e c e`、`i s m`、`m s c`）、英文缩略词（`what's`）及不可辨识片段标记 `[UNK]`（论文仅过滤*整句均为 `[UNK]`* 的样本，局部 `[UNK]` 留在参考文本中）。
- **归一化冲突点与行业倾向**：
  - *冲突 1（中文数字统一方向：TN vs ITN）*：HF `ChineseTextNormalizer` 与 SpeechColab `textnorm_zh.py` 均向 **TN（口语中文汉字，如 `15 -> 十五` / `2011 -> 二零一一`）** 对齐，原因是读音唯一、避免 `15` 与 `十五` / `2007` 与 `二零零七` 歧义；而 FunASR `whisper_mix_normalize.py` 先 TN 再 ITN（向阿拉伯数字对齐）。**推荐采用 TN 方向（参考 HF 与 SpeechColab）**用于通用声学评测，并在 KBot 专属 `numbers_itn` 桶另测 ITN 格式准确率。
  - *冲突 2（口语填充词去留）*：原始逐字稿评测保留 `呃/嗯/uh/um`，而 HF Leaderboard（英语/法语）与 SpeechColab（中文 `呃/啊`）明确**在归一化阶段剔除填充词**，因为人类标注员对是否标注语气词一致性极低。**推荐双轨输出**：主报告给 `Normalized MER`（去填充词、`[UNK]`、展开缩略词、合并空格缩写、统一数字），辅以 `Raw MER` 保留历史可比性。

---

## 4. 顶级 ASR 实验室训练期验证与算力节省实践

| 实验室 / 框架 | 训练中监控指标 | 验证频率与解码策略 | Checkpoint 选择与早停 / 提速手段 | 一手源码引用 |
|---|---|---|---|---|
| **k2-fsa / icefall (Zipformer RNN-T)** | 帧归一化 **Validation Loss**（`simple_loss` + `pruned_loss` + 可选 `ctc/attn_loss`） | 每 `valid_interval` 步（960h 默认 `3000`，100h `800`）仅跑 `compute_validation_loss`（`model.eval()` + 无梯度），**训练循环内不跑解码** | 跟踪 `best_valid_loss` + 在线维护 **`model_avg`（权重滑动/周期平均）**；全量 greedy / modified beam search 解码全部解耦至训练后 `decode.py` | [`icefall/egs/librispeech/ASR/zipformer/train.py:L606-615, L1003-1035`](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/train.py) |
| **WeNet (U2 / U2++ Conformer)** | 验证集 **CV Loss**（CTC + AED）+ **Teacher-forced Token Accuracy (`th_accuracy`)** | 每 epoch / step 窗口跑一次 `executor.cv()` 前向计算，**不跑自回归/beam 解码** | 依据 CV loss 存盘并做 top-K checkpoint 平均；解码统一由独立 `recognize.py` 执行 | [`wenet/wenet/utils/executor.py` `def cv()`](https://github.com/wenet-e2e/wenet/blob/main/wenet/utils/executor.py) |
| **NVIDIA NeMo (Parakeet / Canary)** | `val_loss` + 分布式聚合的 **Greedy `val_wer`**（`wer_num / wer_denom`） | `validation_step` 仅跑高速 greedy decoding（支持 `wer_text_normalize=True`），并每步抽样打印 1 条预测 | 按 `val_wer` 保存 top-K checkpoint；大批量推理、beam search 与 `calculate_rtfx`（配合 `presort_manifest=True` 按时长排序减 padding）放离线 `transcribe_speech.py` | [`NeMo/nemo/collections/asr/metrics/wer.py`](https://github.com/NVIDIA/NeMo/blob/main/nemo/collections/asr/metrics/wer.py); [`examples/asr/transcribe_speech.py`](https://github.com/NVIDIA/NeMo/blob/main/examples/asr/transcribe_speech.py) |
| **HF Distil-Whisper** | `val_loss`（`0.8 * ce_loss + kl_weight * kl_loss`）+ 周期性 **Greedy WER** + 幻觉专项（**IER 插入错误率**、**5-Dup 复读率**） | 每 `eval_steps` 跑一次 `eval_step` + `generate_step`（greedy，且长音频分块限制 `max_new_tokens=128` 截断尾部幻觉） | 训练前用 Teacher WER 过滤伪标签；训练中按 `val_wer` 选优，重点盯防 IER 飙升（早发现解码退化/复读） | [`distil-whisper/training/run_distillation.py:L1367-1374`](https://github.com/huggingface/distil-whisper/blob/main/training/run_distillation.py); [`README.md`](https://github.com/huggingface/distil-whisper/blob/main/README.md); [arXiv:2311.00430](https://arxiv.org/abs/2311.00430) |

---

## 5. KVoice 现状审计与业界标准逐项差距对标

### 5.1 本地文件实测画像

- **打分器** `eval/kbot-nearfield-bench/score_asr.py`（318 行）：
  - 文本归一化仅 `unicodedata.normalize("NFKC", text).strip().lower()`（L31–33）；
  - 分词正则 `_TOKEN_RE`（L23–26）：单个 CJK 汉字或连续 `[A-Za-z0-9]+(?:[._+\-/:#@'][A-Za-z0-9]+)*`；
  - 指标输出：总微平均 `mer`、`zh_cer`、`en_wer`、S/D/I 计数、`term_recall`（含去符号紧凑子串匹配，L88–105）、`silence_hallucination_rate`（L146–154）、单句延迟与 `rtf_p50/p95`（L216–221）。
- **冻结开发评测集** `experiments/asr/data/eval_frozen/eval.jsonl`（400 条，总时长 **2516.3 s ≈ 41.9 min**，4 个等条数子集各 100 条，总计 7,256 ref tokens）：
  - `eval_fleurs_zh`（100 条，981.4s，3,109 tokens，占总微平均权重 **42.8%**）：**17 条**含阿拉伯数字（`15 米`、`2011 年 8 月`、`3 万 只`），**42 条**含中文数字（`二十世纪`、`七艘`、`十九人`），**15 条**含夹杂英文，**1 条**预处理截断变音字母损坏（`eval_fleurs_zh_0059`: `bien élevé` → `bien lev`）。
  - `eval_fleurs_en`（100 条，920.0s，2,082 tokens，占权重 **28.7%**）：**17 条**含阿拉伯数字（`25 to 30`、`35mm`、`15 august 1940`），**11 条**含英文缩略词（`don't`、`who's`），**2 条**英式拼写（`splendours`）。
  - `eval_librispeech_other`（100 条，427.7s，1,465 tokens，占权重 **20.2%**）：**32 条**含英文缩略词（`don't`、`i am` vs `i'm`）。
  - `eval_ascend_cs`（100 条，187.2s，600 tokens，仅占权重 **8.3%**）：**33 条** `<= 2 tokens` 短句，**33 条**含口语填充词（`呃`、`嗯`、`uh`、`um`，含单字 `'呃'`/`'嗯嗯嗯'`），**4 条**含空格缩写（`e c e`、`i s m`、`m s c`），**8 条**含英文缩略词（`what's`），**2 条含裸 `unk` 字符串**（`eval_ascend_cs_0312`、`eval_ascend_cs_0392`）。
  - 全部 400 条中 `terms` 均为空（`0/400`），无 `noise_silence` 条目（`0/400`），无 >30s 长音频。
- **训练期验证循环** `experiments/asr/train_aut_rnnt.py:L430-484`：每 2,000 步同步串行跑 **3 次 400 条全量解码**（`LIVE greedy`、`EMA greedy`、`EMA beam_size=4`），且第 452 行仅用 `min(ov_live, ov_ema)` 选模（`beam_size=4` 结果未用于选模），且未按时长分桶排序、未记录 `val_loss` 与 IER。

### 5.2 本地已有基线实测：缺失归一化导致的量化偏差

在本地已有 400 条冻结盲测预测文件上复跑对比（`Raw` = 现行 `score_asr.py` 仅 NFKC+lower；`Norm` = 仅套用基础双语标准归一化：去中英填充词 + 缩略词展开 + 简单数字统一 + 空格缩写折叠）：

| 已测模型（本地存档预测） | Raw 综合 MER → Norm 综合 MER（差值） | `ASCEND` | `FLEURS-zh` | `FLEURS-en` | `Libri-other` |
|---|---:|---:|---:|---:|---:|
| `Qwen3-ASR-0.6B` (FP16, `artifacts/step2_1_baselines/qwen3_asr_0.6b_preds.jsonl`) | 5.75% → **4.84%** (**-0.91%**) | 19.83 → **17.91** | 4.25 → **3.12** | 5.00 → **4.46** | 4.23 → **4.02** |
| `KVoice-ASR-Pro` (397MB, `artifacts/pro_v96k_b32_al4_400/preds_400.jsonl`) | 6.56% → **5.49%** (**-1.07%**) | 19.17 → **16.13** | 4.92 → **3.54** | 6.44 → **6.04** | 5.05 → **4.82** |
| `Cohere 2.0 Nano` (494MB, `artifacts/step2_1_baselines/cohere-transcribe-2.0-nano-int8_preds.jsonl`) | 8.24% → **7.81%** (-0.43%) | 32.83 → **30.50** | 5.63 → 5.76 | 5.43 → **5.18** | 7.71 → **7.17** |
| `FunASR-Nano-CTC` (252MB, `artifacts/step2_1_baselines/fun-asr-nano-ctc-int8_preds.jsonl`) | 10.92% → **9.56%** (**-1.36%**) | 22.33 → **20.04** | 7.78 → **6.05** | 12.87 → **11.89** | 10.10 → **9.71** |
| `AuT-CTC v3 700h` (135MB, `runs/v3_aut_ctc_700h/eval_400_preds.jsonl`) | 15.67% → **15.13%** (-0.54%) | 32.67 → **31.38** | 10.00 → 10.10 | 23.34 → **22.78** | 9.83 → **9.51** |

**关键洞察**：带内置 ITN 的模型（`Cohere 2.0 Nano`）只差 `0.43%`，而不带 ITN 的轻量声学模型（`FunASR-Nano-CTC`）白白多吃 **`-1.36%`** 的格式罚分！这说明现行未归一化口径**对无 ITN 的纯声学模型存在约 0.9%–1.4% 的系统性不公平惩罚**。

### 5.3 业界标准 vs. KVoice 逐项差距对照表

| 评测维度 | 业界 SOTA 标准（2024–2026） | KVoice 现状（`score_asr.py` + `eval_frozen` + `train_aut_rnnt.py`） | 差距等级与实际影响 | 优先改进建议 |
|---|---|---|---|---|
| **混合语言切分 (MER)** | CJK 按字 + Latin 按词（WeNet `characterize` / ASCEND / SEAME），并拆报 ZH CER + EN WER | `score_asr.py:L23-26, L164-175` 已实现 CJK 单字 + 英文/数字整词切分，并拆报 `zh_cer` 与 `en_wer` | **对齐（优势项）** | 保持，微调单引号与缩写切分规则以兼容英文缩略词归一化 |
| **中文数字 TN/ITN 与繁简统一** | OpenCC `t2s` + `wetext` TN（HF `chinese_normalizer.py`）或 `normalize_nsw`（SpeechColab `textnorm_zh.py`）统一数字写法规约 | **缺失**（仅 `NFKC + lower`）。`eval_fleurs_zh` 中 17% 阿拉伯数字与 42% 中文数字混存 | **高危差距**：`FunASR-Nano` 仅中文一项就多吃 1.73% 假错 | 在 `score_asr.py` 引入 `--norm-mode standard`：中文段做 OpenCC `t2s` + 数字 TN 统一，英文段做 Whisper `EnglishNumberNormalizer` |
| **英文缩略词、英美拼写与变音符号** | Whisper / HF `EnglishTextNormalizer`（`don't→do not`, `i'm→i am`, UK→US, NFKD 去变音） | **缺失**。`eval_librispeech_other` 32%、`fleurs_en` 11%、`ascend` 8% 含缩略词；`fleurs_zh_0059` 被破坏成 `bien lev` | **高危差距**：`i'm` vs `i am` 一处即计 2 错 | 接入标准英文归一化器；修复 `eval_fleurs_zh_0059` 等源文本预处理 |
| **空格分隔缩写（Acronyms）** | HF `EnglishAcronymNormalizer`（`b b c→bbc`, `5 g→5g`）；FunASR `abbr_dispose` | **缺失**。`eval_ascend_cs` 有 4% 样本为 `e c e` / `i s m` / `m s c` | **中危差距**：`ece` 对 `e c e` 一次计 3 错 | 在标准归一化模式中加入 `EnglishAcronymNormalizer`（带 `a`/`i` 最小长度 3 保护） |
| **口语填充词与 `[UNK]` 噪声标签** | HF `_NON_SPEECH_TAGS` + 拉长填充词正则；SpeechColab `--remove_fillers`；WeNet `ignore_words` | **缺失**。`eval_ascend_cs` 33% 含 `呃/嗯/uh/um`，且 2 条含裸 `unk` | **高危差距**：模型不该预测字面 `unk`，`呃/嗯` 严重污染 ASCEND MER | 过滤含 `[UNK]` 样本或忽略 `unk`；标准归一化提供 `strip_fillers` 并双轨汇报 `Raw MER` vs `Norm MER` |
| **专有术语召回 & 幻觉专项** | HF VoiceCodeBench **CTEM**；Distil-Whisper **IER** + **5-Dup 复读率** | `score_asr.py` 已有 `term_recall` 与 `silence_hallucination_rate`，但 `eval_frozen` 中均为 0；缺 IER / 5-Dup | **中危差距**：训练期无法自动报警 C3 在 ASCEND 上触发的插入爆炸 | `score_asr.py` 新增 `ier` 与 `rep_5gram_rate`；在 `eval_frozen_v2` 补入静音/噪声与热词切片 |
| **多数据集聚合方式** | Qwen3-ASR / Open ASR Leaderboard 采用跨数据集 **Macro-Average** + 分集明细 | `score_asr.py` 仅报全量 token 加权的 **Micro-Average**（`fleurs_zh` 权重是 `ascend` 的 5.2 倍） | **中危差距**：混说退化易被长句 FLEURS 淹没 | 同时输出 `macro_mer`（4 类等权均值）与 `micro_mer` |
| **效率指标体系** | 语料级 **RTFx**（越大越好，HF/NeMo）；流式 **TTFT**（Qwen3-ASR） | 仅算逐句 `rtf_p50/p95`，缺语料级 `RTFx` 与 `TTFT` | **低-中危差距**：不便于直接横比公开榜 | 在 `performance` 增报 `rtfx` 与可选 `ttft_p50/p95` |
| **训练期验证与算力效率** | 廉价 `val_loss` / `token_acc` + 按时长分桶的单次 **Greedy**，**离线跑 Beam Search** | 每 2000 步同步跑 3 轮 400 条全量解码（含不参与选模的 `beam=4`），无 `val_loss`、无 IER 报警 | **高危效率浪费**：每次 eval 耗时多 3–4×，且缺早期过拟合/插入爆炸信号 | 1) 每 500 步跑 3 秒 `val_loss`；2) 每 2000 步只跑**按时长分桶的 1 次 EMA greedy**（降耗时 70%+）；3) `beam=4` 仅放训练结束/离线评测；4) 自动监控 `IER` 触发早停 |

---

## 6. 未证实（Unverified / 缺少公开一手源码）

1. **Qwen3-ASR 内部完整文本归一化脚本细节**：`QwenLM/Qwen3-ASR` 仓库与论文 `arXiv:2601.21337` 明确说明了贪婪解码、WER/CER 语种划分与 Macro-Average 规则，但未在主仓库公开发布其论文 Table 3 所用的完整评估归一化脚本代码。
2. **SenseVoice 官方论文中英文基准表的精确归一化配置**：`FunAudioLLM/SenseVoice` 的 `README.md` 以图片形式展示了基准对比结果，未给出精确打分脚本命令（FunASR 主仓的 `whisper_mix_normalize.py` 位于 `fun_asr_nano` 配方下，尚无一手证据证明 SenseVoiceSmall 原论文表格逐字复用同一脚本）。

---

## 7. 未解问题（Open Questions，需团队决策）

1. **历史基线可比性策略（双轨过渡）**：升级 `score_asr.py` 引入标准归一化后，是否保留 `--norm-mode raw` 并在训练与报告中同时输出 `raw_mer` 与 `norm_mer`（双轨对比），待核心基线统一重算后再将 `norm_macro_mer` 设为主门禁？
2. **`eval_frozen` 原地修补 vs. 新建 `eval_frozen_v2`**：是否冻结旧版 `eval_frozen` 不动，新建 `eval_frozen_v2`（修复 2 条裸 `unk` 与 `bien lev` 损坏、补充 `AISHELL-1 test` 干净中文公认标尺 + `LibriSpeech test-clean` + 静音反事实切片，方便与外部论文直接对标）？
3. **训练期快速验证节奏**：是否将训练期验证升级为“每 500 步跑 3 秒 `val_loss` + 每 2,000 步跑按时长分桶单次 `EMA greedy`（同步打 `Norm MER` + `Macro MER` + `IER` 幻觉报警）+ 训练后离线跑 `beam=4`”？
