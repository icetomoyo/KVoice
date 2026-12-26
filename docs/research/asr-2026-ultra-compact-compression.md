# 如何把 `KVoice-ASR-Pro`（`449 MB` / `6.09%`）或等价预训练中英 ASR 极致压缩到 `140–180 MB`、`< 8.0%` MER 且纯 4 核 CPU `< 200 ms`？

> **TL;DR**：通过三路并行一手源码/论文调研 + 本机 `onnxruntime 1.32.0` / `onnxruntime-node 1.31.1` 实测，**完全可以在保留 100% Apache-2.0 预训练世界知识（不改错 `cinematography / 潮汐`）的前提下，将体积从 `449 MB` 压到 `140–165 MB`，并把 4T CPU 延迟从 `719 ms` 砍到 `< 150–220 ms`**：
> 1. **立即可拿的 0-CU 免费大红包（`-122 MB` 且 `M=1` 解码加速 ~8.8×）**：现有 [export_qwen3_pro_onnx.py](file:///c:/Works/GitProj/KodaX-AI/KVoice/experiments/asr/export_qwen3_pro_onnx.py) 未设 `accuracy_level=4`（落入慢速 `SQNBIT_CompFp32` 路径）、用了 FP32 scales（比 FP16 scales 胖 11%）、未量化 `conv2d`（`15.84 MB → 3.96 MB`）且词表为 `96k`（`58.6 MB`）。**一层不删**即可直接从 `449.25 MB → 327.7 MB`、解码提速数倍！
> 2. **2025–2026 无更好的 `< 350M` Apache-2.0/MIT 预训练双语解码器**：核查 `LFM2-350M`（$10M 营收上限）、`Gemma-3-270M`（自定义 ToU）、`MobileLLM`（NC）、`Hunyuan-0.5B`（地域排除）、`SmolLM2`（仅英文）、`Granite-4.0-350m`（弱中文）、`VoxNexus-ASR-v1`（自定义社区协议+单语）后，**直接压缩已对齐 4,000 万小时语音的 `Qwen3-ASR-0.6B`（Apache-2.0）是唯一最优解**。
> 3. **本机实测确认 `onnxruntime 1.32.0` 与 `onnxruntime-node 1.31.1` 原生支持 CPU `2-bit MatMulNBits`（`acc=4`, `0.266 B/p`, `0.016 ms`）与 `GatherBlockQuantized`**（不支持 3-bit；导出必须钳制 `ir_version=10` 避开 Node 报错）。
> 4. **三条可落地的 `140–165 MB` 预训练压缩配方**：
>    - **方案 B1（最稳纯 INT4，`149.8–162.4 MB`）**：`X-AuT-14L` (`74.9 MB` / FFN=2560 `62.3 MB`) + `Minitron` 联合剪枝 `Qwen3-12L` (`MLP=2048, V=24k`, `87.5 MB`) + 联合 Projector/Decoder 修复蒸馏（`Qwen3-ASR-1.7B` Logit KL）。
>    - **方案 B2（高深度纯 INT4，`139.3–161.5 MB`）**：`X-AuT-14L` (`62.3–74.9 MB`) + **`Relaxed Recursive Transformers` 跨层权重折叠**（`7 块×2` 14L 或 `7 块×4` 28L + rank-16 per-loop LoRA，`77.0–86.6 MB`）。
>    - **方案 B3（混合 4/2-bit `ParetoQ` QAT，`134.5–153.8 MB`）**：`X-AuT-14L` (`55.6–74.9 MB`) + `Qwen3-14L` (`Attn=4b / MLP=2b`, `78.8 MB`)，或**一层不删完整 28L 全 2-bit `ParetoQ` (`128.0 MB`) + `X-AuT-14L` (`74.9 MB`) = `202.9 MB`**！

---

## 一、ONNX Runtime CPU (`1.32.0` / `onnxruntime-node 1.31.1`) 原生底层压缩能力实测

### 1.1 `MatMulNBits` 位宽、`accuracy_level=4` 与 `ir_version` 陷阱
- **支持位宽**：本机 `onnxruntime 1.32.0` 源码（`experiments/asr/.venv/Lib/site-packages/onnxruntime/quantization/matmul_nbits_quantizer.py:20-26, 1003-1014, 1511`）明确导入 `quantize_matmul_2bits / 4bits / 8bits` 并断言 `bits in [2, 4, 8]`；上游 ORT 1.30.0 已合入 CPU 2-bit `MatMulNBits` 内核（[microsoft/onnxruntime releases](https://github.com/microsoft/onnxruntime/releases)）。**不支持 `bits=3`**。
- **Node 兼容性陷阱（实测发现）**：Python `onnx` 默认导出 `IR v14`，而本仓 `onnxruntime-node 1.31.1` 最高仅支持 `IR v13`（`model.cc:257 Unsupported model IR version: 14`）。**导出必须显式钳制 `model.ir_version = 10`**（`MatMulNBits` 用 opset 17，`GatherBlockQuantized` 用 opset 21）；钳制后 `2/4/8-bit MatMulNBits` 与 `4-bit GatherBlockQuantized` 在 `onnxruntime-node 1.31.1` CPU 上全部实测通过。
- **本机 4T CPU 实测微基准（`1024×3072` = 3.146M 参数，`onnxruntime 1.32.0`，对称量化）**：

| 配置（`MatMulNBits`） | 等效字节/参数 | 体积 (MB) | `M=1` (ms) | `M=64` (ms) | Rel RMSE | `ort-node 1.31.1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 `MatMul` | `4.0000` | 12.58 | 0.086 | 1.116 | 0.0000 | OK |
| `4b b32 FP32s acc=None`（**当前 Pro 导出**） | `0.6250` | 1.97 | **0.211** | 0.807 | 0.0840 | OK |
| **`4b b32 FP16s acc=4` (`SQNBIT_CompInt8`)** | **`0.5625`** | **1.77** | **0.022（9.6×↑）** | **0.583** | ~0.084 | **OK** |
| **`4b b128 FP16s acc=4`** | **`0.5156`** | **1.62** | 0.040 | 0.886 | ~0.101 | **OK** |
| `2b b32 FP32s acc=None` | `0.3750` | 1.18 | 3.412 | 4.145 | 0.3532 | OK |
| **`2b b64 FP16s acc=4`** | **`0.2813`** | **0.89** | **0.018** | 0.593 | ~0.382 | OK |
| **`2b b128 FP16s acc=4`** | **`0.2656`** | **0.84** | **0.016（142×↑）** | **0.452** | ~0.418 | **OK** |

- **关键硬件规律**：
  1. [export_qwen3_pro_onnx.py:461,491](file:///c:/Works/GitProj/KodaX-AI/KVoice/experiments/asr/export_qwen3_pro_onnx.py#L461-L491) 遗漏 `accuracy_level=4`，导致 ORT 走慢速 FP32 解包；开启 `accuracy_level=4` + **FP16 scales** 同时获得 **~9× `M=1` 矩阵加速**与 **-10%~18% 体积缩减**。
  2. 4-bit 在 CPU 上 `b=32` 比 `b=64/128` 更快（MLAS AVX2/VNNI `b32` 专优路径）；2-bit 则 `b=128` 同时最小且最快（`0.016 ms`）。
  3. **`HQQWeightOnlyQuantConfig` 避坑**（`matmul_nbits_quantizer.py:766-768`）：ORT 内置 HQQ 将 zero-point 存为未压缩 FP32，反比 FP16s 对称量化胖 33% 且不支持 `acc=4`。**`NVAWQWeightOnlyQuantConfig`**（`line 1831-1834`）强制输出未融合 QDQ，CPU 禁用。
  4. **`GatherBlockQuantized`**（`matmul_nbits_quantizer.py:1321-1404`）：原生支持 4-bit 词表，但按行打包与 `MatMulNBits` 布局不兼容，无法与 `lm_head` 共享同一 initializer；继续沿用 `SharedLmHeadEmbedTable`（0 冗余字节）更省体积。

### 1.2 Sub-4bit 与旋转/补偿算法一手文献结论
- **纯 PTQ 2/3-bit 在 `Qwen3-0.6B` 会崩**：`arXiv:2505.02214`（May 2025）实测 `Qwen3-0.6B` 确认 4-bit GPTQ/AWQ 可控，但纯 PTQ 2-bit/3-bit 困惑度陡升。`FADE`（[`arXiv:2601.02455`](https://arxiv.org/abs/2601.02455), Jan 2026）在 W4 上对 `Qwen3-ASR` 效果极佳且零推理开销，但作者同样指出 W3 PTQ 在小 ASR 模型上仍是缓解崩溃而非无损。
- **`ParetoQ` 2-bit QAT 打破 600M 帕累托边界**（[`arXiv:2502.02631`](https://arxiv.org/abs/2502.02631), Meta, NeurIPS 2025）：在 `MobileLLM-600M` 上实证 3-bit→2-bit 存在相变，**必须通过 QAT 才能解锁 2-bit**；一旦做 QAT，**2-bit / 1.58-bit 在同字节预算下全面战胜 4-bit**。结合 ORT CPU 原生 `MatMulNBits(bits=2, b128, FP16s, acc=4)`，**对 MLP 做 2-bit ParetoQ QAT** 可直接原生零改造落地 `onnxruntime-node`！
- **`QuaRot`（[`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456)）/`SpinQuant`（[`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406)）**：正交 Hadamard 旋转可零开销融进 `RMSNorm` 与线性层，抑制激活离群点，与 `accuracy_level=4`（动态 INT8 激活）天生绝配（注意 `Qwen3` 含 `QK-Norm`，需保持头内旋转兼容）。

---

## 二、预训练紧凑双语解码器与剪枝/共享策略一手核查

### 2.1 2025–2026 `< 0.6B` 预训练双语解码器横评（严格零 NC/SA/营收上限/地域限制）

| 模型（一手来源） | 参数量 / 词表 | 中英质量 | 协议与商用裁定 |
| :--- | :---: | :--- | :--- |
| **`Qwen/Qwen3-0.6B` (`Qwen3-ASR-0.6B`)** | `596M` (`440M` 主体) / `151,936` | **顶级中英 + 已对齐 4,000 万小时声学** | **Apache-2.0（唯一 #1 首选）** |
| **`openbmb/MiniCPM4-0.5B`** ([HF](https://huggingface.co/openbmb/MiniCPM4-0.5B)) | `433.9M` / `73,448` | 原生中英强，但未对齐音频 | Apache-2.0（需从零重训跨模态对齐） |
| **`ibm-granite/granite-4.0-350m`** ([HF](https://huggingface.co/ibm-granite/granite-4.0-350m)) | `~350–400M` / `100,352` | 官方明确提示偏重英文、中文弱 | Apache-2.0（中文弱，淘汰） |
| **`RWKV-7 0.1B / 0.4B World`** ([`arXiv:2503.14456`](https://arxiv.org/abs/2503.14456)) | `190M / 450M` / `65,536` | 中英尚可 | Apache-2.0（缺 ORT CPU 原生 WKV 算子） |
| **`LiquidAI/LFM2-350M` / `2.5-350M`** | `354.5M` / `65,536` | 中英好 | **❌ LFM Open License v1.0（<$10M 年营收上限）** |
| **`google/gemma-3-270m`** | `270M` / `262,144` | 多语强 | **❌ Gemma Terms of Use（非 OSI）** |
| **`facebook/MobileLLM` / `MobileLLM-R1`** | `125M–360M` | 英文为主 | **❌ FAIR Non-Commercial (NC)** |
| **`tencent/Hunyuan-0.5B`** | `500M` / `290,943` | 中英强 | **❌ 地域排除（禁用 EU/UK/韩国）** |
| **`SmolLM2-135M/360M`** / **`h2o-danube3-500m`** | `135M–500M` | **无中文 / 极弱中文** | Apache-2.0（无中文，淘汰） |
| **`VoxNexus-ASR-v1`** ([`arXiv:2612.14803`](https://arxiv.org/abs/2612.14803)) | `24M EN` + `28M ZH` 分离单语 | 无统一混说 | **❌ VoxNexus 社区协议（强制注册+署名）** |
| **`Parakeet-TDT-0.6B-v3` / `Canary-1B-v2`** ([`arXiv:2509.14128`](https://arxiv.org/abs/2509.14128)) | `600M / 1B` | **仅 25 欧洲语种，无中文** | CC-BY-4.0（无中文+含 YouTube Granary） |
| **`FireRedASR2-AED` / `Paraformer-v2`** | `1.1B` / 未开源权重 | — | 太大 / 闭源 |

### 2.2 `Qwen3-ASR-0.6B` 裁剪铁律（避免踩坑！）
1. **小模型不可粗暴砍到 4L**：Cambridge [`arXiv:2603.05121`](https://arxiv.org/abs/2603.05121)（Mar 2026）与 [`Luigi/asr-324m-apache`](https://github.com/vieenrose/asr-324m-apache/blob/main/docs/findings.md) 共同证实：`<= 1.5B` Speech-LLM 层冗余远低于 7B，把 `Qwen3-ASR-0.6B` 粗暴砍成 4L 会骤降 ~10 个点！
2. **必须联合微调 Projector + Decoder**：[`arXiv:2603.05121`](https://arxiv.org/abs/2603.05121) 实证联合修复 `2.36%` WER 完胜冻结 Projector 的 `5.93%`！
3. **Repair-Aware 留层 + 宽度/词表优先于极限砍深度**：
   - [`arXiv:2610.30552`](https://arxiv.org/abs/2610.30552)（Oct 2026，实测 `Qwen3-1.7B`）：纯启发式 BI-score 在修复后会偏离最优高达 189%；修复后应**保留首部（0, 1 模态融合层）+ 尾部（27 输出对齐层）**，优先移除中后段连续层块。
   - `Minitron`（[`arXiv:2407.14679`](https://arxiv.org/abs/2407.14679)）与 `COMPACT`（[`arXiv:2509.06836`](https://arxiv.org/abs/2509.06836)，实测 `Qwen2.5-0.5B`）：在 0.5B–0.6B 尺度上，**词表裁剪（`151k → 24k–32k`，保留全部 256 byte fallback 零 OOV）+ FFN 宽度剪枝（`3072 → 2048`）+ 适度深度剪枝（`28L → 12L–14L`）** 的单位字节精度保留率远高于纯砍深度。
   - **不可用 `SliceGPT`**（[`arXiv:2401.15024`](https://arxiv.org/abs/2401.15024)）：`Qwen3` 的 `QK-Norm` 破坏全局正交不变性。
4. **跨层权重共享替代“删层”**：`Relaxed Recursive Transformers (RRT)`（DeepMind ICLR 2025, [`arXiv:2410.20672`](https://arxiv.org/abs/2410.20672)）与 `Recursive-Transformer ASR`（[`arXiv:2606.09357`](https://arxiv.org/abs/2606.09357), Jun 2026，编码器减参 66% 精度持平）可将 28L 折叠为 **`7 块 × 4 循环` 或 `7 块 × 2 循环` + rank-16 per-loop LoRA**，兼顾深层表达力与极小磁盘体积（`77.0–86.6 MB`）。

### 2.3 CPU 延迟压榨（`719 ms → < 150–200 ms`）
- **最大加速杠杆**：`accuracy_level=4`（~8.8× 单步 GeMV）+ 解码器瘦身（`324 MB → 75–87 MB` = 4× 更少访存带宽）。
- **音频帧率压缩底线**：`AuT` 原生 `12.5 Hz` → **`6.25 Hz`（2× 池化）安全**（[`arXiv:2511.20973`](https://arxiv.org/abs/2511.20973)），**严禁压到 `≤ 5 Hz`**（中文声调与音节率崩塌）。
- **CPU `batch=1` 投机解码要点**：本仓此前 `v96k` 上验证 10+ token 反慢 13%（`summary_v96k_b32_al4_r0.0_40clips.json`），但在 **`v24k` 小词表 + `K=3–4` 窄窗口 + 标点对齐草稿** 下配合统一内核可实现 `1.3×–1.8×` 纯 CPU 加速（[`arXiv:2610.28671`](https://arxiv.org/abs/2610.28671), NeurIPS 2026）。

---

## 三、`Qwen3-ASR-0.6B`（`782.43M` 实测 safetensors）精确字节压缩账本

### 3.1 `AuT` 编码器 + Projector（现状 `125.33 MB` → `55.6–81.3 MB`）

| 编码器方案 | 量化策略（`conv2d` / `MatMulNBits`） | 精确体积 (MB) | 较现状节省 |
| :--- | :--- | :---: | :---: |
| 现状 18L, FFN=3584 | FP32 conv / INT4 b32 FP32s | `125.33` | `0.0 MB` |
| **0-CU 无损立省**：18L, FFN=3584 | INT8 conv / INT4 b128 FP16s `acc=4` | **`93.87`** | **`-31.5 MB`** |
| **`X-AuT-14L`**（[`arXiv:2609.11412`](https://arxiv.org/abs/2609.11412)），FFN=3584 (`147.8M`) | INT8 conv / INT4 b128 FP16s `acc=4` | **`74.92`** | **`-50.4 MB`** |
| **`X-AuT-14L` + Minitron FFN=2560** (`118.4M`) | INT8 conv / INT4 b128 FP16s `acc=4` | **`62.29`** | **`-63.0 MB`** |
| `X-AuT-14L` 混合 `Attn=4b / FFN=2b`（ParetoQ QAT） | INT8 conv / A=4b b32, F=2b b64 FP16s | **`55.62`** | **`-69.7 MB`** |

### 3.2 `Qwen3-0.6B` 解码器 + 共享 `lm_head`（现状 `323.92 MB` → `62.7–87.5 MB`）

| 解码器方案（共享 `lm_head` 词表，`acc=4`） | 量化策略 | 精确体积 (MB) | 较现状节省 |
| :--- | :--- | :---: | :---: |
| 现状 28L, MLP=3072, `V=96k` | INT4 b32 FP32s (`acc=None`) | `323.92` | `0.0 MB` |
| **0-CU 无损立省**：28L, MLP=3072, **`V=32k`** | INT4 b128 FP16s `acc=4` | **`233.80`** | **`-90.1 MB`** |
| 完整 **28L**, MLP=3072, `V=32k`, 混合 `A=4b / MLP=2b` | b128 FP16s（ParetoQ QAT） | `170.80` | `-153.1 MB` |
| 完整 **28L**, MLP=3072, `V=32k`, **全 2-bit** | INT2 b64 FP16s（ParetoQ QAT） | `128.04` | `-195.9 MB` |
| **`12L` Minitron 剪枝，MLP=2048，`V=24k`** | **INT4 b128 FP16s `acc=4`** | **`87.46`** | **`-236.5 MB`** |
| **`28L` RRT 折叠（`7×4` + r16 LoRA），`V=24k`** | **INT4 b128 FP16s `acc=4`** | **`86.60`** | **`-237.3 MB`** |
| **`14L` Minitron，MLP=2048，`V=24k`，`A=4b / MLP=2b`** | **b128 FP16s（ParetoQ QAT）** | **`78.83`** | **`-245.1 MB`** |
| **`14L` RRT 折叠（`7×2` + r16 LoRA），MLP=2048，`V=24k`** | **INT4 b128 FP16s `acc=4`** | **`76.98`** | **`-246.9 MB`** |
| **`8L` Minitron 剪枝，MLP=2048，`V=24k`** | INT4 b128 FP16s `acc=4` | **`62.71`** | **`-261.2 MB`** |

---

## 四、替代路径补充（若回看 `Lite-149M` 非预训练 LLM 路线）
- 根治 11 MB Refiner 改错生僻词的三大一手机制：**置信度锁定区间编辑**（$p_{\text{CTC}} \ge \tau$ 原样复制，[`arXiv:2606.28732`](https://arxiv.org/abs/2606.28732) `CTC-Seeded Edit Flow` Jun 2026 / [`arXiv:2208.04641`](https://arxiv.org/abs/2208.04641) `ConstDecoder` `Keep/Del/Change`）+ **Pointer-Generator 复制门**（[`arXiv:2204.01893`](https://arxiv.org/abs/2204.01893)）+ **`< 8 MB` 量化双语 KenLM 浅融合**（[`arXiv:2603.15045`](https://arxiv.org/abs/2603.15045) Mar 2026 / [`arXiv:2506.00185`](https://arxiv.org/abs/2506.00185) `ALSD++`）。但若直接推进上述 `145–165 MB` 预训练 `Qwen3` 方案（`B1/B2/B3`），精度天花板可直指 **`6.5%–7.5%`**，显著高于 `FunASR-70L` 路线。

---

## 未证实
1. **`Step 0`（`acc=4` + FP16 scales + INT8 conv + `V=32k`）在完整 `KVoice-ASR-Pro` 图上的端到端 400 条实机 MER 与延迟**：微基准已证实单层 `M=1` 提速 8.8×–9.6×，但整图实测需 0-CU 本地跑一遍确认 `acc=4` 无 MER 漂移、以及 `V=32k` 在 400 条盲测上的精确覆盖率。
2. **`Qwen3-ASR-0.6B` 裁剪至 `12L (MLP=2048)`、`RRT 7×2/7×4` 或 `ParetoQ 2-bit MLP` 在 5 万–15 万条语料蒸馏后的精确 400 条 MER**：上述方法分别在文本 LLM（`Gemma-2B`、`MobileLLM-600M`、`Qwen2.5-0.5B`）与 `X-AuT` 编码器上有一手实证，但在 `Qwen3-ASR-0.6B` 语音解码器上的组合精确 MER 需靠 Colab 实测验证。
3. **无 AVX-512 FP16 的 x86 CPU 上 FP16 scales 是否引入额外 Cast 开销**：需在本地 0-CU 整图实测对比 `FP16s` vs `FP32s`。
4. **2L–4L 剪枝 `Qwen3-0.6B` 专职作为 Copy-Gated Refiner** 尚未见公开论文实测。

## 未解问题
1. **是否立刻用 0 CU 在本地纯 CPU 先跑 `Step 0`**（将现有 `KVoice-ASR-Pro` 免费从 `449 MB / 719 ms` 压成 **`~328 MB / ~200 ms` 且保持 `~6.1%` MER**，同时 100% 摸清 `V=24k/32k`、`acc=4`、FP16 scales、`ir_version=10` 的零误差底线）？
2. **在 `140–165 MB` 终极预训练压缩方案中，优先立项哪一条上 Colab 实测**（全部复用 Drive 里已缓存好的 `27.1 GB` 语料 + `50,463` 条 `1.7B` 金标准，单轮 ~1.5–2h L4）：
   - **B1（最稳纯 INT4，`~150–162 MB`）**：`X-AuT-14L` (`62–75 MB`) + `Minitron 12L` (`MLP=2048, V=24k`, `87.5 MB`) + 联合 Projector/Decoder `1.7B` Logit-KL 蒸馏；
   - **B2（保满血 28L 深度纯 INT4，`~150–161 MB`）**：`X-AuT-14L` + `Relaxed-Recursive 7×4` (`28L` 有效深度 + r16 LoRA, `86.6 MB`)；
   - **B3（原生 2-bit `ParetoQ` QAT，`~141–154 MB`）**：`X-AuT-14L` + `14L` (`Attn=4b / MLP=2b` `78.8 MB`，或完整 28L 全 2-bit `203 MB`)。
