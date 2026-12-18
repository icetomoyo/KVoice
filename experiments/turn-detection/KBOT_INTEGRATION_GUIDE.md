# KBot 一体化本地轮次检测集成指南（`kvoice-turn-hybrid-v2-clean` · 100% 零 SA 商用版）

本文档面向 **KBot 客户端集成**，提供可直接纳入 KBot 闭源商业安装包的 **100% 零 ShareAlike** 离线模型资产、完整张量与决策契约、性能/资源实测数据、能力边界与代码接入指南。

- **100% 零 SA / 零 NC 商用纯净版（`v0.2.1` 平衡终极版）**：`models/release/kvoice-turn-hybrid-v2-clean/`（总计 **`17.26 MB`**，已内置 `silero-vad.onnx` + 因果蒸馏哨兵 `B2-Clean-Full` + `L2_fc2` 选择性 INT8 `A1-Clean-Full`）。全部基座与训练语料仅含 **MIT + Apache-2.0 + CC-BY-4.0**，**零 `CC-BY-SA-4.0`、零 `NC`**，闭源商业分发仅需常规署名。
- **零 KVoice 依赖**：无需安装或启动 KVoice 服务，纯本地 `onnxruntime` CPU 离线运行。
- **零 PyTorch / Transformers 依赖**：Python 参考实现 [kvoice_td/hybrid.py](kvoice_td/hybrid.py) 仅依赖 `numpy` + `onnxruntime`；TypeScript / Node / Rust 也可按本文档契约直接调用 `onnxruntime-node` / `ort`。

---

## 1. 模型包清单与打包位置（`v2-clean`，总计 `17.26 MB`）

运行 `python package_hybrid_release.py --variant v2-clean` 可随时一键复现产出目录：
`experiments/turn-detection/models/release/kvoice-turn-hybrid-v2-clean/`（建议随 KBot 安装包打入 `resources/models/kvoice-turn-hybrid-v2-clean/`，不进 ASAR，`.gitattributes` 对 `*.onnx` / `*.bin` 声明 `binary`）。

| 文件名 | 大小 | SHA-256（前 16 位，完整值见 `policy.json`） | 许可 | 职责 |
|---|---:|---|---|---|
| `silero-vad.onnx` | `2.14 MB` | `a4a068cd6cf1ea83` | MIT | **Silero VAD v5**：单步 `0.082 ms / 32 ms`，替代能量 VAD 彻底根治普通房噪清零静默计时器的问题 |
| `sentinel_b1_fp32.onnx` | `3.31 MB` | `b96db043cf5871a4` | MIT + Apache-2.0 + CC-BY-4.0 | **20 ms 因果蒸馏哨兵（`B2-Clean-Full h256`，零 SA）**：全程跟跑音频，拦截 `64.2%` 停顿与 `100%` 纯静音 |
| `judge_a1_sel_int8.onnx` | `11.75 MB` | `b2e83df3f3bfd524` | MIT + Apache-2.0 + CC-BY-4.0 | **8s 语义终审裁判（`A1-Clean-Full L2_fc2` 选择性 INT8，零 SA）**：全 4 层解冻 + 保留异常敏感层 `L2_fc2` FP32（量化误差降 `5.1×`，决策一致率 `98.0%`） |
| `whisper_mel_filters.bin` | `0.06 MB` | `039ce818842793b3` | MIT | 精确 `(201, 80)` 小端 `float32` Whisper Slaney 梅尔滤波器矩阵（跨语言 `< 1e-6` 零误差复现） |
| `policy.json` | `5.9 KB` | — | — | 锁定推荐阈值、两档运行配置（`balanced` / `snappy_assistant`）、张量契约、零 SA 溯源与文件校验和 |
| `test_vectors.json` | `1.6 KB` | — | — | 跨语言集成验证用黄金输入输出测试向量（`tolerance = 1e-4`） |

---

## 2. 模型能力与开源标杆对照（单核 CPU，26 场独立真实会话 / 463 对严格盲测）

| 能力维度 | `kvoice-turn-hybrid-v2-clean`（**`v0.2.1` 100% 零 SA**） | 开源标杆 `Smart Turn v3.2` | 开源流式 `CueLight Nano` | 关键结论 |
|---|---:|---:|---:|---|
| **商业闭源合规性** | **✅ 100% 零 SA（`MIT + Apache-2.0 + CC-BY-4.0`）** | ✅ BSD-2 + CC-BY-4.0 | ✅ Apache-2.0 | **直接随闭源商业安装包分发，仅需常规署名** |
| **463 对严格盲测（配对正确率 / AUC）** | **`81.64%` / `0.7862`**（`zh 0.7489 / en 0.8070 / 混说 0.7906`）\* | `65.3%` / `0.6471`（`zh 0.5914 / en 0.6790 / 混说 0.7690`） | `62.4%` / `0.6123`（`zh 0.587 / en 0.609`） | **总分领先 Smart Turn `+0.1391` / 中文领先 `+0.1575`！** |
| **外部人机对话完整度 (`ext_smart_turn`)** | **`0.9712`**（**中文 `0.9587`** / 英文 **`0.9793`**） | `0.9777`（中文 `0.9485`） | `0.930`（中文 `0.701`） | **中文人机对话直接反超 `Smart Turn v3.2`！** |
| **26 场真实会话延迟 (`balanced`)** | 平均 **`860.6 ms`** / 提前 **`46.3%`** / 抢话 `7.11%`（模型 `3.11%`） | 平均 `994.8 ms` / 提前 `10.6%` / 抢话 `6.22%` | 平均 `1010 ms` / 提前 `6.0%` / 抢话 `5.33%` | 比 Smart Turn 快 **`134 ms`**，提前收句高 **4.4 倍** |
| **近讲 1 对 1 (`snappy_assistant`)** | 平均 **`631.5 ms`**（中位 **`434 ms`**）/ 提前 **`60.0%`** / **抢话仅 `4.13%`（模型 `1.65%`）** | 平均 `776 ms`（中位 `832 ms`）/ 提前 `25.5%` / 抢话 `8.26%` | 平均 `714 ms`（中位 `832 ms`）/ 提前 `30.5%` | **抢话率只有 Smart Turn 一半，中位响应快 `398 ms`！** |
| **中文改口防抢话 (`KBot-rhythm`)** | **`0 / 4` 抢话 ✅** | **`3 / 4` 狂打 `0.98+` ❌** | `0 / 4` 抢话 ✅ | 中文停顿、犹豫、改口零乱打断 |
| **双指令连续回放句内误切率** | **`0.0%` ✅**（`1500 ms` 间隔 `100%` 切分） | `0.0%` ✅ | `25.0%` ❌ | 不会把连续短指令半路误切 |
| **纯静音/底噪行为反事实门禁** | **全部通过 ✅**（纯静音误触 **`0.0%`**） | ❌（纯静音误触 `23.3%`） | ✅（`0.0%`） | 蒸馏哨兵彻底堵死静音/底噪误触发 |
| **CPU 与内存开销（单核）** | **~`0.50 CPU 秒/分`（含 Silero VAD）** / 内存 ~`68 MB` | `0.30 CPU 秒/分` / 内存 `50 MB` | `~0.27 CPU 秒/分` | 跳过 `64.2%` A1 调用；4 核满载并发 ASR 压测 **`0 / 3,000` 超时** |

*\*注：`v2-clean` 训练全程零使用 `CAiRE/ASCEND`（`0` 条样本），463 对盲测中的 `ASCEND` 部分均为 100% 零样本泛化成绩。*

### 2.2 诚实边界与注意事项
1. **务必使用内置 `silero-vad.onnx`，不要挂在纯能量 VAD 上**：在 415 条真实收句实测中，纯能量 VAD 在 `-47 dBFS` 房噪下有 `33%–44%` 卡死不进静默，且轻尾音抖动达 `381 ms`；切换内置 `silero-vad.onnx`（`2.14 MB` MIT）后正常进静默率提升至 **`97.4%` 近讲 / `95.9%` 远场**。
2. **远场高回声多人会议室偏保守**：在 4–8 人远场中文会议（`AISHELL-4`）上，模型以安全为主，平稳退回 `1000 ms` 兜底不乱抢话。
3. **起评静默底线与推理节流**：不要将 `min_silence_ms` 调低至 `< 350 ms`；建议在独立 Worker 内运行本包（与 Sherpa ASR 子进程分离避免阻塞与 Windows `onnxruntime.dll` 冲突），同一停顿内 A1 推理冷却节流建议 `150–200 ms`。

---

## 3. 运行时决策流程与接口契约（KBot 接入只需 3 个调用点）

在独立 Turn-Detector Worker 中加载 `kvoice-turn-hybrid-v2-clean/` 的 3 个 ONNX 文件（全单线程 `intraOpNumThreads = 1, interOpNumThreads = 1`）：

```text
麦克风 16 kHz Mono Float32 PCM（内部余数缓冲切块，零未来静音补零）
  ├─► 每 32 ms (512 samples) ──► silero-vad.onnx (0.082 ms) ──► 滞回判定说话/静默，维护 vad_silence_ms
  ├─► 每 20 ms (320 samples) ──► sentinel_b1_fp32.onnx (0.08 ms) ──► 更新 p_b2 + 写入 8s 环形缓冲
  └─► 当已开口且 vad_silence_ms >= min_silence_ms 时触发检查（默认 balanced 档）：
        1) 若 vad_silence_ms >= max_wait_ms (1000 ms) ──► 立即收句 ("timeout")
        2) 若 p_b2 < b1_gate (0.35)                   ──► 哨兵否决，不唤醒 A1，继续等 ("b1_veto")
        3) 否则取出 8s 环形缓冲 ──► Whisper 80-Mel ──► judge_a1_sel_int8.onnx (~35 ms) ──► p_a1
           ⚠️ 关键因果保护：若推理期间 Silero VAD 检测到用户重新开口或 turn_generation 变化，必须直接丢弃本次结果！
        4) 若 0.65 * p_a1 + 0.35 * p_b2 >= 0.57       ──► 立即收句 ("hybrid_confirm")
           否则继续等待下一次检查（间隔 150-200 ms 节流）或 max_wait_ms 兜底 ("judge_wait")
  └─► 每次收句提交 / TTS 打断 / 麦克风静音 / 切源 ──► 调用 reset() 清空 VAD、B2 隐藏状态与 8s 环形缓冲，递增 turn_generation！
```

> **两档锁定参数（见 `policy.json`）**：
> - `balanced`（**默认推荐**）：`min_silence_ms = 550`，`max_wait_ms = 1000`，`b1_gate = 0.35`，`0.65 * p_a1 + 0.35 * p_b2 >= 0.57`。
> - `snappy_assistant`（近讲 1 对 1 快响应）：`min_silence_ms = 350`，`max_wait_ms = 850`，`b1_gate = 0.20`，`0.75 * p_a1 + 0.25 * p_b2 >= 0.55`。

### 3.1 ONNX 张量契约（供 TypeScript / Node / Rust / C++ 直接对接）

1. **内置神经 VAD `silero-vad.onnx`（每 32 ms / 512 采样调用一次，单线程）**
   - 推荐滞回参数（同 `policy.json`）：`frame_samples = 512`，`context_samples = 64`，`start_threshold = 0.50`，`start_min_frames = 2`（连续 2 帧确认开口），`end_threshold = 0.35`。
   - 输入：
     - `input`: `float32[1, 576]`（上一帧尾部 `64` 采样上下文 + 当前帧 `512` 采样；首帧上下文全 0）
     - `state`: `float32[2, 1, 128]`（初始全 0，每步传入上一步的 `stateN`）
     - `sr`: `int64[]`（标量 `16000`）
   - 输出：`output: float32[1, 1]`（语音概率 `[0, 1]`）、`stateN: float32[2, 1, 128]`。

2. **蒸馏哨兵 `sentinel_b1_fp32.onnx`（每 20 ms / 320 采样调用一次，单线程）**
   - 输入：
     - `audio_chunk`: `float32[1, 320]`（`16 kHz` 单声道归一化至 `[-1.0, 1.0]`）
     - `fe_state`: `float32[1, 240]`（初始全 0，每步传入上一步的 `new_fe_state`）
     - `h0`: `float32[1, 256]`（初始全 0，每步传入上一步的 `new_h0`）
     - `h1`: `float32[1, 256]`（初始全 0，每步传入上一步的 `new_h1`）
   - 输出：`p_end: float32[1, 1]`、`new_fe_state: float32[1, 240]`、`new_h0: float32[1, 256]`、`new_h1: float32[1, 256]`。

3. **语义裁判 `judge_a1_sel_int8.onnx`（仅约 `36%` 停顿按需调用，单线程）**
   - 输入：`input_features: float32[1, 80, 800]`（**与 Smart Turn v3.2 100% 同构**，若 KBot 已有 Smart Turn 的 Whisper 80-Mel 提取器，直接加载 `whisper_mel_filters.bin` 并将汉宁窗升至 `Float64` 即可 `< 1e-6` 精确复现）。
   - 输出：`p_end: float32[1, 1]`。
   - **纯数值 20 行 Whisper 80-Mel 提取步骤**：
     1. 取最新 `128,000` 采样（不足 8 秒在**左侧补零**）；
     2. 零均值单位方差归一化：`x = (x - mean(x)) / sqrt(var(x) + 1e-7)`；
     3. 两端各做 `200` 点镜像填充（reflect pad），用 400 点周期汉宁窗 `0.5 * (1 - cos(2*pi*n/400))`（`float64`）、步长 `hop = 160` 切出前 `800` 帧；
     4. 每帧做 400 点实数 FFT 取功率谱 `re^2 + im^2` 得 `(800, 201)`，右乘 `whisper_mel_filters.bin` `(201, 80)` 得 `(800, 80)`；
     5. 取 `log10(max(mel, 1e-10))` 转置为 `(80, 800)`，截断动态范围 `max(v, max_all - 8.0)`，最后 `(v + 4.0) / 4.0` 转 `float32`。

### 3.2 Python 零 PyTorch 极简调用示例

```python
from kvoice_td.hybrid import KVoiceHybridTurnDetector

detector = KVoiceHybridTurnDetector.from_bundle(
    "models/release/kvoice-turn-hybrid-v2-clean",
    profile="balanced",   # 或 "snappy_assistant"
    threads=1,
    verify_sha256=True,
)

# 1. 音频回调（每 20 ms = 320 samples @ 16 kHz）：
p_b2 = detector.feed_pcm_20ms(pcm_320_float32)

# 2. 当内置 silero-vad.onnx 报静默时：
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

## 4. KBot 集成验收 Checklist（上线前 4 步必验）

1. **文件与 SHA-256 校验**：启动时校验 `silero-vad.onnx`、`sentinel_b1_fp32.onnx`、`judge_a1_sel_int8.onnx` 与 `whisper_mel_filters.bin` 4 份二进制的 SHA-256（见 `policy.json`）；校验失败或原生加载异常时自动无感降级回 `base_vad`。
2. **数值一致性验收**：加载 `test_vectors.json` 中的 `pure_silence_1s`（`p_b1 = 0.0117, p_a1 = 0.0017 → b1_veto`）与 `sine_440hz_0.8s_plus_0.6s_silence`（`p_b1 = 0.3809, p_a1 = 0.3275 → judge_wait`），确认 KBot `onnxruntime-node` 输出绝对误差 `<= 1e-4`。
3. **状态重置与因果保护验收**：连续两轮对话之间调用 `reset()`，确认无隐藏状态残留；`A1` 异步推理期间用户续说或 `turn_generation` 推进时，迟到评分必须被丢弃（`stale_discarded`）。
4. **合规署名与默认灰度**：在 KBot `NOTICE` / `THIRD_PARTY_NOTICES.txt` 中按 `policy.json -> licenses_and_provenance` 常规署名 `snakers4/silero-vad` (MIT)、`openai/whisper-tiny` (MIT)、`AISHELL-4` (Apache-2.0)、`smart-turn-data-v3.2-train` (CC-BY-4.0) 与 `AMI` (CC-BY-4.0)（**无任何 ShareAlike / NonCommercial 条款**）；首版默认启用 `balanced` 档（`550 ms / 1000 ms / b1_gate=0.35 / 0.65·A1 + 0.35·B2 >= 0.57`），设置中开放 `snappy_assistant` 与 `base_vad` 切换。
