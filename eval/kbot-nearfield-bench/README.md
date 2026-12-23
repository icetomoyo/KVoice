# KBot 统一评测尺与合规门禁（`eval/kbot-nearfield-bench`）

本目录是 KVoice 全链路（**KWS 唤醒词 / Turn 轮次检测 / ASR 中英混说识别 / 噪声反事实门禁**）共享的统一打分器、合成术语词库与训练前自动化合规校验工具。

> **数据策略（公开多环境数据集优先，无需人工大规模录音）**：
> - **主力自动化评测集**直接复用公开多说话人/多环境标注集：`AISHELL-1 test`（Apache-2.0）、`Common Voice zh-CN test`（CC0-1.0）、`Google FLEURS cmn_hans_cn / en_us`（CC-BY-4.0）、`LibriSpeech test-clean / test-other`（CC-BY-4.0）、`Google Speech Commands v2`（CC-BY-4.0）、`MUSAN / RIRS_NOISES`（噪声/混响）以及 `CAiRE/ASCEND test`（仅离线混说盲测，严禁入训）。
> - `prompts_v1.jsonl`（240 条 KBot 场景句）主要用于**喂给 KBertViTs 批量生成中英技术术语/唤醒词合成增广与测试集**；`record_helper.py` 仅作发版前按需 30 秒真声抽检的可选小工具（不强制录制；若录制则保存在 gitignored 的 `recordings/`，严禁进训练集）。

---

## 1. 文件一览

| 文件 | 职责 |
|---|---|
| `prompts_v1.jsonl` | **240 条分层 KBot 真实桌面场景剧本**：`daily_zh`（50）、`code_switch_tech`（60）、`numbers_itn`（35）、`pause_repair`（35）、`kws_wake`（30：15 正例 + 15 近音负例）、`noise_silence`（30：静音/键盘/底噪反事实） |
| `record_helper.py` | 16 kHz Mono PCM WAV 交互式桌面麦克风录音助手，支持按类别录制、断点续录、重录与跳过 |
| `score_asr.py` | 中英混说统一打分器：输出整体 **MER**、中文 **CER**、英文 **WER**、**技术术语召回率（Term Recall）**、**静音/底噪幻觉率**、分桶明细及 **CPU 延迟 / RTF P50 & P95** |
| `compliance_gate.py` | 训练前自动化合规门禁：基于 [`docs/compliance/registry.json`](../../docs/compliance/registry.json) 硬性拦截黑名单（含 `AISHELL-4`、`WenetSpeech`、`SenseVoiceSmall` 非标准协议等）、未登记来源、评测集泄漏与超标合成占比 |
| `test_bench.py` | 剧本完整性、打分器与合规门禁单元测试 |

---

## 2. 常用命令

### 运行本目录单元测试（零额外依赖）

```powershell
python -m unittest eval/kbot-nearfield-bench/test_bench.py -v
```

### 用桌面麦克风录制个人近场评测基准（免全局装包）

```powershell
uv run --with sounddevice --with numpy python eval/kbot-nearfield-bench/record_helper.py `
  --speaker spk01 `
  --mic "desktop-mic" `
  --env "office-quiet" `
  --resume
```

- 建议首轮至少先录完 `kws_wake`（30 条，直接服务 M1 KWS）+ `code_switch_tech`（60 条）+ `noise_silence`（30 条），再补齐其余 120 条。
- 可通过 `--category kws_wake` 按类别分批录制。

### 对任意 ASR 推理结果跑统一打分

预测文件 `predictions.jsonl` 每行格式：`{"id": "cs_001", "hyp": "把 git branch 切到 main", "audio_sec": 2.4, "infer_ms": 145.0}`

```powershell
python eval/kbot-nearfield-bench/score_asr.py `
  --prompts eval/kbot-nearfield-bench/prompts_v1.jsonl `
  --predictions path/to/predictions.jsonl `
  --out-json eval/kbot-nearfield-bench/outputs/report.json
```

### 训练前跑自动化合规门禁

```powershell
python eval/kbot-nearfield-bench/compliance_gate.py `
  --manifest path/to/train_manifest.jsonl `
  --max-synthetic-ratio 0.25 `
  --require-snapshots
```
