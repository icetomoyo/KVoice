# KVoice 数据、教师模型与权重合规政策（DATA_POLICY）

> 状态：强制执行（2026-12-23）｜配套注册表：[registry.json](registry.json) ｜ 校验器：[compliance_gate.py](../../eval/kbot-nearfield-bench/compliance_gate.py)

本政策适用于 KVoice 仓库下**全部后续语音模型研发与发布**（KWS、ASR、NS、VAD、标点/ITN 及未来 `turn-detection` 升级版），确保 KVoice 产出的代码与模型权重均可无障碍纳入 **MPL-2.0 开源发布**与 **KBot 商业闭源安装包**（仅需常规署名）。

---

## 1. 五条不可逾越的合规铁律

1. **Zero-SA（零传染条款）**：严禁任何带 ShareAlike 传染义务的语料或权重（如 `CC-BY-SA-4.0`、`GPL`、`AGPL`）进入商用训练集或初始化底座。
2. **Zero-NC / Zero-ND（零非商与零禁止衍生）**：严禁任何 `CC-BY-NC-*`、`CC-BY-NC-ND-*`、学术专用协议（如 AISHELL-2、WenetSpeech、KeSpeech）进入训练集或教师池。
3. **仅接受标准 OSI / Creative Commons 宽松许可**：
   - 允许列表：`MIT`、`Apache-2.0`、`BSD-2-Clause`、`BSD-3-Clause`、`CC-BY-4.0`、`CC0-1.0`、`Unlicense`、`ISC`。
   - **非标准自定义模型协议**（如 `FunASR MODEL_LICENSE`、带商业限制或社区行为撤销条款的自定义协议）**默认不纳入**商用发布权重底座或蒸馏教师，除非经项目负责人书面豁免并登记例外。
4. **禁止未授权网络抓取与未授权真人录音**：
   - 严禁爬取 B 站、YouTube、播客、有声书等版权不明音视频作为训练集；
   - 严禁采集或回流用户日常使用 KBot 的语音数据；
   - 自采评测或补盲录音必须由知情同意的录制者签认商业授权（个人开发者本人自录需在本地清单显式标注 `speaker_consent: self_authored_commercial_ok`），且**原始音频一律不提交至 Git**。
5. **先快照，后入库（Snapshot Before Ingest）**：
   - 任何新数据集、预训练底座或教师模型在下载用于训练之前，必须先在 [`docs/compliance/licenses/`](licenses/README.md) 存档其**原始上游 `LICENSE` / 模型卡条款全文快照**与来源版本号/URL，并登记进 [`registry.json`](registry.json)；
   - 训练启动前必须通过 `python eval/kbot-nearfield-bench/compliance_gate.py` 自动化门禁检查，任意一项未登记或命中黑名单即**硬性阻断训练**。

---

## 2. 教师模型环境与洁净室隔离规范（`.venv-teacher`）

沿用 KBertViTs 验证成熟的洁净室隔离机制：

1. **物理环境隔离**：所有离线大教师模型（如 `Qwen3-ASR-1.7B`、`FireRedASR2-AED`）及合成语音生成器（如 **KBertViTs** 离线批量合成脚本）均运行在独立的 `.venv-teacher/` 虚拟环境中，绝不与学生训练环境 `.venv/` 或节点运行时 `packages/kvoice-runtime/` 混装依赖。
2. **仅允许标准宽松许可教师**：用于伪标签清洗、软分布（Logits/特征）蒸馏或合成语料生成的教师模型，同样必须满足第 1 节许可白名单（例如 `Qwen3-ASR` Apache-2.0、`FireRedASR2` Apache-2.0、自研洁净室 `KBertViTs`）。
3. **数据接口洁净边界**：`.venv-teacher` 只能输出带完整溯源字段（`source_id`、`teacher_id`、`teacher_license`、`confidence`）的离线清单/特征/合成波形，并记录合成占比（ASR 合成补盲严格受控，与真实语料分列统计）。

---

## 3. 已核查白名单与黑名单摘要

完整机器可读定义见 [`registry.json`](registry.json)（一切以该注册表与上游原始 `LICENSE` 快照为准）。

### 3.1 商用白名单（Zero-SA & Zero-NC）

| `source_id` | 名称 | 类型 | 许可 | 主要用途 |
|---|---|---|---|---|
| `aishell1_slr33` | AISHELL-1 (`OpenSLR 33`) | 数据集（zh ~178h） | `Apache-2.0` | ASR / KWS 负样本 / NS 干净人声 |
| `aishell3_slr93` | AISHELL-3 (`OpenSLR 93`) | 数据集（zh ~85h） | `Apache-2.0` | ASR / KWS 负样本 / 多说话人基底 |
| `thchs30_slr18` | THCHS-30 (`OpenSLR 18`) | 数据集（zh ~30h） | `Apache-2.0` | ASR 中文补充基底 |
| `common_voice_zh` | Mozilla Common Voice `zh-CN` / `zh-HK` | 数据集（zh ~1,075h / ~143h） | `CC0-1.0` | 经双教师清洗后作为核心真实噪声中文基底 |
| `common_voice_en` | Mozilla Common Voice `en` | 数据集（en） | `CC0-1.0` | 英文真实麦克风基底 |
| `librispeech_slr12` | LibriSpeech (`OpenSLR 12`) | 数据集（en ~960h） | `CC-BY-4.0` | 英文基底 / KWS 负样本 |
| `libriheavy` | LibriHeavy | 数据集（en 50,000h，按需抽样） | `Apache-2.0` | 英文与大小写/标点基底 |
| `musan_slr17` | MUSAN (`OpenSLR 17`) | 噪声数据集 | `CC-BY-4.0` | 动态加噪增广（全链路通用） |
| `rirs_noises_slr28` | RIRS_NOISES (`OpenSLR 28`) | 混响与噪声数据集 | `Apache-2.0` | 模拟房间混响与远场（全链路通用） |
| `google_speech_commands_v2` | Google Speech Commands v0.02 | 数据集（10.5 万条关键词 + 噪声） | `CC-BY-4.0` | KWS 全自动基准验证与真实负样本 |
| `google_fleurs` | Google FLEURS (`cmn_hans_cn` / `en_us`) | 数据集（多说话人实录） | `CC-BY-4.0` | 中/英自动化离线评测基准 |
| `ami_ihm` | AMI Meeting Corpus (IHM) | 数据集（en） | `CC-BY-4.0` | 轮次检测 / 英文对话负样本 |
| `smart_turn_v32_train` | `pipecat-ai/smart-turn-data-v3.2-train` | 数据集（多语） | `CC-BY-4.0` | 轮次检测 |
| `silero_vad_v5` | `snakers4/silero-vad` | 推理内置模型 | `MIT` | 内置神经 VAD |
| `whisper_family` | `openai/whisper-*`（含 `tiny`/`small`/`large-v3-turbo`） | 底座/教师模型 | `MIT` | 路线 B 候选底座 / Turn A1 底座 |
| `qwen3_asr` | `Qwen/Qwen3-ASR-0.6B` / `1.7B` | 教师模型 | `Apache-2.0` | ASR 伪标签清洗与软蒸馏教师 |
| `firered_asr2` | `FireRedTeam/FireRedASR2-AED` / `LLM` | 教师模型 | `Apache-2.0` | ASR 双教师交叉清洗与软蒸馏教师 |
| `kbertvits_synth` | 自研洁净室 KBertViTs 合成语音 | 自有合成管线 | `MPL-2.0`（自有） | KWS 正样本合成 / ASR 15–25% 中英术语补盲 |
| `kbot_self_recorded` | KBot 开发者本人授权自录近场音频 | 自有评测/少量补盲 | 自有商用授权 | M0 评测尺（**评测集严禁进训练**）/ 少量近场校准 |

### 3.2 明确黑名单（严禁入库训练或商用打包）

| `source_id` | 名称 | 实际风险 / 许可 | 禁止原因 |
|---|---|---|---|
| `aishell4_slr111` | AISHELL-4 (`OpenSLR 111`) | `CC-BY-SA-4.0` | ShareAlike 传染条款（违反 Zero-SA） |
| `aishell2` | AISHELL-2 | 定制学术协议 | 禁止免费商用 |
| `wenetspeech` | WenetSpeech / WenetSpeech4TTS | 仅限非商 + 底层版权不明 | 非商且存在原始音视频版权风险 |
| `kespeech` | KeSpeech | 定制非商协议 | 明文禁止商用与再分发 |
| `emilia_raw` | Emilia 原始 101k h | `CC-BY-NC-4.0` | 非商限制 |
| `st_cmds_slr38` | ST-CMDS (`OpenSLR 38`) | `CC-BY-NC-ND-4.0` | 非商且禁止衍生 |
| `primewords_slr47` | Primewords (`OpenSLR 47`) | `CC-BY-NC-ND-4.0` | 非商且禁止衍生 |
| `aidatatang_slr62` | Aidatatang_200zh (`OpenSLR 62`) | `CC-BY-NC-ND-4.0`（已撤回） | 非商且数据权利人已撤回 |
| `magicdata_slr68` | MagicData (`OpenSLR 68`) | `CC-BY-NC-ND-4.0` | 非商且禁止衍生 |
| `ascend_sa` | `CAiRE/ASCEND` | `CC-BY-SA-4.0` | ShareAlike（仅允许离线零样本评测，严禁训练） |
| `moonshine_zh` | Useful Sensors Moonshine 中文多语权重 | Moonshine Community License（非商） | 中文权重禁止商用 |
| `sensevoice_weights` | `FunAudioLLM/SenseVoiceSmall` 权重 | FunASR `MODEL_LICENSE`（非标准 OSI） | 按用户拍板严格限定标准 MIT/Apache-2.0，排除自定义协议 |

---

## 4. 历史资产合规复核项（透明追踪）

- **`AUDIT-001`（2026-12-23 登记）**：已发布的 `kvoice-turn-hybrid`（`v0.2.1`）在 [`NOTICE`](../../NOTICE) 中曾将 `AISHELL-4 (OpenSLR 111)` 标注为 `Apache-2.0`。经 M0 核查 OpenSLR 111 与 HuggingFace 官方页面，`AISHELL-4` 的实际协议为 **`CC-BY-SA-4.0`**。
  - **处置要求**：
    1. 所有新模块（M1 KWS、M2 ASR 等）严禁使用 `AISHELL-4`；
    2. 在进行 `kvoice-turn-hybrid` 下一次发版或进入 KBot 正式商业打包前，核对本地缓存的 AISHELL-4 原始压缩包内 LICENSE 文本，并规划 **`kvoice-turn-hybrid v0.2.2`（剔除 AISHELL-4 后的 100% 严格 Zero-SA 复训版）**，用 `AISHELL-1 / AISHELL-3 + Common Voice zh + smart-turn-data-v3.2-train (CC-BY-4.0)` 补齐中文停顿样本并重新过全套盲测门禁。
