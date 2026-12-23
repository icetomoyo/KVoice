# KVoice 通用轻量中英离线 ASR 实验（`experiments/asr`）

本目录是 KVoice **Phase 2（Offline-on-VAD/Turn 通用轻量纯 ONNX 中英混说 ASR）** 的独立洁净室训练、蒸馏、量化、评测与离线打包工程。

## 核心目标与约束

- **零 `sherpa-onnx-node`、纯 `onnxruntime-node`**：全部使用标准 ONNX 算子，单步非自回归 CTC 推理，直接插进 [`@kvoice/runtime`](../../packages/kvoice-runtime/README.md)，彻底消除 Windows `onnxruntime.dll` 冲突。
- **体量与速度目标**：INT8 ONNX **`50–130 MB`**（较 264 MB–1.01 GB 方案缩小 `2×–8×`），普通桌面 CPU 5 秒整句推理 **`<= 300 ms`（`RTF <= 0.15`）**。
- **严格合规（Zero-SA / Zero-NC / 仅标准 OSI）**：全流程受 [`DATA_POLICY.md`](../../docs/compliance/DATA_POLICY.md) 与 [`compliance_gate.py`](../../eval/kbot-nearfield-bench/compliance_gate.py) 自动门禁约束，公开多环境数据集优先，不依赖人工大规模录语料。

## 统一契约下的 A vs B 双路线 PoC 对照

两条路线共享同一套 **变长 80-Mel 前端（复用 `whisper_mel_filters.bin`，免 30 s 补零）**、同一套 **中英双语词表（`vocab.json`）**、同一份 **Zero-SA 训练语料池** 与同一套 **公开多环境评测尺**（`Google FLEURS cmn_hans_cn / en_us`、`AISHELL-1 test`、`LibriSpeech test-clean/other`、`CAiRE/ASCEND test` 零样本混说）：

| 路线 | 学生架构 | 预估参数 / INT8 体积 | 特点 |
|---|---|---|---|
| **路线 A（100% 从零蒸馏）** | `ConformerCtcModel`（4× 卷积下采样 + 12 层轻量 Conformer，`d=384`） | `~42M` / **`~44 MB`** | 100% 从零随机初始化（洁净室 MPL-2.0），CPU 最快 |
| **路线 B（MIT 底座剪层非自回归化）** | `WhisperEncoderCtcModel`（`openai/whisper-small` MIT Encoder 剪 12→8 层 + 变长位置编码切片 + 2× 下采样 CTC 头，移除自回归 Decoder） | `~60M` / **`~62 MB`** | 合法继承 68 万小时多语声学预训练鲁棒性，去掉慢解码器与 30 s 补零，单步非自回归推理 |

## 环境准备

```powershell
cd C:\Works\GitProj\KodaX-AI\KVoice\experiments\asr
uv sync --python 3.12
```

## 标准工作流

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = '.'

# 1. 运行全量管线与 A/B 模型/ONNX 导出不变量自检
uv run python -m unittest tests/test_asr_pipeline.py -v

# 2. 归档上游原始 LICENSE 快照并拉取首个公开多环境基准与 PoC 训练集（自动过合规门禁）
uv run python prepare_data.py --preset poc_fast --archive-licenses

# 3. 训练路线 A（从零 Conformer-CTC）与路线 B（MIT Whisper-small 8L CTC）
uv run python train.py --route a --data-dir data/poc_fast --run-name poc_route_a --epochs 15
uv run python train.py --route b --data-dir data/poc_fast --run-name poc_route_b --epochs 8

# 4. 导出 FP32 + 选择性 INT8 ONNX、生成黄金向量并在单/4核 CPU 测 RTF 与 MER
uv run python export_onnx.py --ckpt runs/poc_route_b/best.pt --out-dir models/release/poc_route_b
```
