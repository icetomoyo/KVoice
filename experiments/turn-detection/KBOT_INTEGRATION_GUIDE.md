# KBot 一体化本地轮次检测集成指南（`kvoice-turn-hybrid-v2-clean` / `v1`）

本文档面向 **KBot 客户端集成**，提供可直接纳入 KBot 自带安装包的离线模型资产、完整技术契约、性能/资源实测数据、能力边界与代码接入指南。

- **100% 零 SA 商用纯净版已就绪（`v0.2.1` 平衡终极版，推荐随闭源安装包发布）**：`models/release/kvoice-turn-hybrid-v2-clean/`（总计 **`17.26 MB`**，已内置 `silero-vad.onnx` + 蒸馏哨兵 `B2-Clean-Full` + `L2_fc2` 选择性 INT8 `A1-Clean-Full`，训练与底座仅含 **MIT + Apache-2.0 + CC-BY-4.0**，**零 `CC-BY-SA-4.0`、零 `NC`**，只需常规署名即可闭源商业分发）。
- **零 KVoice 依赖**：无需安装或启动 KVoice 服务，纯本地 `onnxruntime` CPU 离线运行。
- **零 PyTorch / Transformers 依赖**：Python 参考实现 [kvoice_td/hybrid.py](file:///C:/Works/GitProj/KodaX-AI/KVoice/experiments/turn-detection/kvoice_td/hybrid.py) 仅依赖 `numpy` + `onnxruntime`；TypeScript / Node / Rust 也可按本文档契约直接调用 `onnxruntime-node` / `ort`。

---

## 1. 模型包清单与打包位置（推荐 `v2-clean`，总计 `17.26 MB`）

运行 `python package_hybrid_release.py --variant v2-clean` 可随时一键复现产出目录：
`experiments/turn-detection/models/release/kvoice-turn-hybrid-v2-clean/`（研究版 `v1` 可用 `--variant v1` 复现）。

| 文件名 | 大小 | SHA-256（`v2-clean` 前 16 位，完整值见 `policy.json`） | 职责 |
|---|---:|---|---|
| `silero-vad.onnx` | `2.14 MB` | `a4a068cd6cf1ea83` | **Silero VAD v5（MIT）**：单步 `0.082 ms/32ms`，替代能量 VAD 彻底根治普通房噪清零静默计时器的问题 |
| `sentinel_b1_fp32.onnx` | `3.31 MB` | `b96db043cf5871a4` | **20ms 因果蒸馏哨兵（`B2-Clean-Full h256`，零 SA）**：全程跟跑音频，拦截 `64.2%` 停顿与 100% 纯静音 |
| `judge_a1_sel_int8.onnx` | `11.75 MB` | `b2e83df3f3bfd524` | **8s 语义终审裁判（`A1-Clean-Full L2_fc2` 选择性 INT8，零 SA）**：全 4 层解冻 + 保留异常敏感单层 `L2_fc2` FP32（量化误差直降 5.1×，决策一致率 `98%`） |
| `whisper_mel_filters.bin` | `0.06 MB` | `039ce818842793b3` | 精确 `(201, 80)` 小端 `float32` Whisper Slaney 梅尔滤波器矩阵（跨语言 `<1e-6` 零误差复现） |
| `policy.json` | `5.9 KB` | — | 锁定推荐阈值、两档运行配置（`balanced` / `snappy_assistant`）、张量契约与文件校验和 |
| `test_vectors.json` | `1.6 KB` | — | 跨语言集成验证用黄金输入输出测试向量（`tolerance = 1e-4`） |

---

## 2. 模型能力与双版本对照（单核 CPU，26 场独立真实会话 / 463 对严格盲测）

| 能力维度 | `v2-clean`（**`v0.2.1` 100% 零 SA 商用推荐**） | `v1`（含 ASCEND 研究版） | 开源标杆 `Smart Turn v3.2` | 关键结论 |
|---|---:|---:|---:|---|
| **商用合规性** | **✅ 100% 零 SA（MIT+Apache2+CC-BY-4.0）** | ⚠️ 含 CC-BY-SA-4.0 | ✅ BSD-2 + CC-BY-4.0 | **`v2-clean` 可直接随闭源商业软件打包** |
| **463 对严格盲测（配对正确率 / AUC）** | **`81.64%` / `0.7862`**（`zh 0.749 / en 0.807 / 混说 0.791`）* | `80.56%` / `0.7945`（`zh 0.748 / en 0.813 / 混说 0.849`） | `65.3%` / `0.6471`（`zh 0.591 / en 0.679 / 混说 0.769`） | **零样本配对正确率与中文单科已全面反超 `v1`，领先 Smart Turn `+0.139` / 中文 `+0.158`！** |
| **外部人机对话完整度 (`ext_smart_turn`)** | **`0.9712`**（**中文 `0.9587`** / 英文 **`0.9793`**） | `0.9312`（中文 `0.9442`） | `0.9777`（中文 `0.9485`） | **中文人机对话直接反超 `Smart Turn v3.2` 与 `v1`！** |
| **26 场真实会话延迟 (`balanced`)** | 平均 **`860.6 ms`** / 提前 **`46.3%`** / 抢话 `7.11%` | 平均 `815.6 ms` / 提前 `61.9%` / 抢话 `6.44%` | 平均 `994.8 ms` / 提前 `10.6%` / 抢话 `6.22%` | 比 Smart Turn 快 **`134 ms`**，提前收句高 **4.4 倍** |
| **近讲 1 对 1 (`snappy_assistant`)** | 平均 **`631.5 ms`**（中位 **`434 ms`**）/ 提前 **`60.0%`** / **抢话仅 `4.13%`（模型 `1.65%`）** | 平均 `554 ms` / 提前 `77%` | 平均 `776 ms` / 提前 `25.5%` / 抢话 `8.26%` | **抢话率只有 Smart Turn 一半，中位响应快 `398 ms`！** |
| **中文改口防抢话 (`KBot-rhythm`)** | **`0 / 4` 抢话 ✅** | **`0 / 4` 抢话 ✅** | **`3 / 4` 狂打 `0.98+` ❌** | 中文停顿、犹豫、改口零乱打断 |
| **纯静音/底噪行为反事实门禁** | **全部通过 ✅**（纯静音误触 **`0.0%`**） | **全部通过 ✅**（`0.0%` 误触） | ❌（纯静音误触 `23.3%`） | 蒸馏哨兵彻底堵死静音/底噪误触发 |
| **CPU 与内存开销（单核）** | **~`0.50 CPU秒/分`（含 Silero VAD）** / 内存 ~`68 MB` | ~`0.31 CPU秒/分` / 内存 ~`60 MB` | `0.30 CPU秒/分` / 内存 `50 MB` | 跳过 `64.2%` A1 调用；4 核满载并发 ASR 压测 **`0 / 3,000` 超时** |

*\*注：`v2-clean` 训练全程零使用 `ASCEND`，463 对盲测中的 `ASCEND` 部分均为 100% 零样本泛化成绩。*

### 2.2 诚实边界与注意事项
1. **务必使用内置 `silero-vad.onnx`，不要挂在纯能量 VAD 上**：在 415 条真实收句实测中，纯能量 VAD 在 `-47 dBFS` 房噪下有 33%–44% 卡死不进静默，且轻尾音抖动达 381 ms；切换 `silero-vad.onnx`（2.14 MB MIT）后正常进静默率提升至 **97.4% 近讲 / 95.9% 远场**。
2. **远场高回声多人会议室偏保守**：在 4–8 人远场中文会议（`AISHELL-4`）上，模型以安全为主，平稳退回 `1000ms` 兜底不乱抢话。
3. **起评静默底线**：不要将 `min_silence_ms` 调低至 `< 350ms`；A1 同一停顿内冷却节流建议 `150 ms`。

---

## 3. 运行时决策流程与接口契约（KBot 接入只需 3 个调用点）

KBot 现有的 **Silero VAD（32ms 帧）** 保持不变，只需把 `kvoice-turn-hybrid-v1` 挂在音频采集链路与 VAD 停顿判断之间：

```text
麦克风 16kHz Mono PCM
  ├─► 每 20ms (320 samples) ──► sentinel_b1_fp32.onnx (0.08ms) ──► 更新 p_b1 + 写入 8s 环形缓冲
  └─► 现有 Silero VAD ──► 当静默时长 vad_silence_ms >= min_silence_ms 时触发检查：
        1) 若 vad_silence_ms >= max_wait_ms (1000ms) ──► 立即收句 ("timeout")
        2) 若 p_b1 < b1_gate (0.65)                 ──► 哨兵否决，不唤醒 A1，继续等 ("b1_veto")
        3) 否则取出 8s 环形缓冲 ──► Whisper 80-Mel ──► judge_a1_sel_int8.onnx (26ms) ──► p_a1
           ⚠️ 关键因果保护：若 26ms 推理期间 VAD 检测到用户重新开口说话，必须直接丢弃本次结果！
        4) 若 0.60 * p_a1 + 0.40 * p_b1 >= 0.60     ──► 立即收句 ("hybrid_confirm")
           否则继续等待下一次检查或 max_wait_ms 兜底 ("judge_wait")
  └─► 每次收句提交 / TTS 打断 / 麦克风静音切换 ──► 调用 reset() 清空 B1 隐藏状态与 8s 环形缓冲！
```

### 3.1 ONNX 张量契约（供 TypeScript / Node / Rust / C++ 直接对接）

1. **哨兵 `sentinel_b1_fp32.onnx`（每 20ms 调用一次，单线程 `intraOpNumThreads=1`）**
   - 输入：
     - `audio_chunk`: `float32[1, 320]`（`16 kHz` 单声道归一化至 `[-1.0, 1.0]`）
     - `fe_state`: `float32[1, 240]`（初始全 0，每步传入上一步的 `new_fe_state`）
     - `h0`: `float32[1, 256]`（初始全 0，每步传入 `new_h0`）
     - `h1`: `float32[1, 256]`（初始全 0，每步传入 `new_h1`）
   - 输出：`p_end: float32[1, 1]`、`new_fe_state: float32[1, 240]`、`new_h0: float32[1, 256]`、`new_h1: float32[1, 256]`。

2. **裁判 `judge_a1_sel_int8.onnx`（仅约 27% 停顿按需调用，单线程 `intraOpNumThreads=1`）**
   - 输入：`input_features: float32[1, 80, 800]`（**与 Smart Turn v3.2 100% 同构**，若 KBot 已有 Smart Turn 的 Whisper 80-Mel 提取器可直接复用！）。
   - 输出：`p_end: float32[1, 1]`。
   - **若需在 TypeScript/Rust 自行实现 Whisper 80-Mel（20 行代码，与 HuggingFace 误差 `< 1e-6`）**：
     1. 取最新 `128,000` 采样（不足 8 秒在**左侧补零**）；
     2. 零均值单位方差归一化：`x = (x - mean(x)) / sqrt(var(x) + 1e-7)`；
     3. 两端各做 `200` 点镜像填充（reflect pad），用 400 点周期汉宁窗 `0.5 * (1 - cos(2*pi*n/400))`、步长 `hop=160` 切出前 `800` 帧；
     4. 每帧做 400 点实数 FFT 取功率谱 `re^2 + im^2` 得 `(800, 201)`，右乘 `whisper_mel_filters.bin` `(201, 80)` 得 `(800, 80)`；
     5. 取 `log10(max(mel, 1e-10))` 转置为 `(80, 800)`，截断动态范围 `max(v, max_all - 8.0)`，最后 `(v + 4.0) / 4.0` 转 `float32`。

### 3.2 Python 零 PyTorch 极简调用示例

```python
from kvoice_td.hybrid import KVoiceHybridTurnDetector

detector = KVoiceHybridTurnDetector.from_bundle(
    "models/release/kvoice-turn-hybrid-v1",
    profile="balanced",   # 或 "snappy_assistant"
    threads=1,
    verify_sha256=True,
)

# 1. 音频回调（每 20ms = 320 samples @ 16kHz）：
p_b1 = detector.feed_pcm_20ms(pcm_320_float32)

# 2. Silero VAD 报静默时：
gen = detector.turn_generation
decision = detector.check_pause(
    vad_silence_ms=current_vad_silence_ms,
    speech_resumed_during_eval=vad_detected_new_speech,
    expected_generation=gen,
)
if decision.should_end:
    commit_user_turn()
    detector.reset()
```

---

## 4. KBot 集成验收 Checklist（上线前 3 步必验）

1. **数值一致性验收**：加载 `test_vectors.json` 中的 `pure_silence_1s` 与 `sine_440hz_0.8s_plus_0.6s_silence`，确认 KBot 运行时输出的 `p_b1` 与 `p_a1` 误差 `<= 1e-4`（证明音频缩放、20ms 切片与 80-Mel 提取完全无误）。
2. **状态重置验收**：连续两轮对话之间调用 `reset()`，确认不会残留上一句隐藏状态，且若 `A1` 异步推理期间用户续说，结果必须被丢弃。
3. **默认灰度建议**：首版默认启用 `balanced` 档（`550ms` 起评 / `1000ms` 兜底 / `b1_gate=0.65` / `0.6·A1 + 0.4·B1 >= 0.60`），确认真机体验后再开放 `snappy_assistant` 档切换。
