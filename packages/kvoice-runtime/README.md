# `@kvoice/runtime`

零 Python、零运行时强制依赖的通用离线语音前端 Node ESM 包。专为普通桌面 CPU 高效运行与低成本嵌入式集成设计（支持 KBot 及任意 Node / Electron 应用无缝接入）。

## 核心特性

- **宿主 `ort` 依赖注入**：由宿主应用传入已安装的 `onnxruntime-node` 模块，避免多份 `onnxruntime.dll` 原生冲突；支持 `provider: 'auto'` 安全降级回 CPU。
- **即插即用模块化**：
  - `createSileroVad()`：内置 Silero VAD v5（MIT，32 ms 帧 + 滞回状态机 + `vadSilenceMs` 跟踪）
  - `createTurnDetector()`：完整 `kvoice-turn-hybrid` 双通路融合（20 ms 因果蒸馏哨兵 B2 + 按需 8 s Whisper 80-Mel 选择性 INT8 裁判 A1 + `turnGeneration` 因果丢弃保护）
  - `createVoicePipeline()`：统一编排 VAD + Turn + 可插拔 `asr` / `kws`（用户自定义唤醒）/ `denoiser` 适配器，支持任意长度 16 kHz Float32 PCM 输入（零未来静音补零）。
- **单源纯数值预处理与黄金向量门禁**：内置零依赖 Float64 400 点混合基 FFT Whisper 80-Mel 提取器，与 Python `PureNumpyWhisperMel` 误差 `< 1e-6`，并通过 `test_vectors.json` `<= 1e-4` 跨语言验收。

## 快速接入示例

```js
import * as ort from 'onnxruntime-node';
import { createVoicePipeline } from '@kvoice/runtime';

const pipeline = await createVoicePipeline({
  ort,
  turn: {
    bundleDir: './models/kvoice-turn-hybrid-v2-clean',
    profile: 'balanced', // 或 'snappy_assistant'
    threads: 1,
    verifySha256: true,
  },
  // 后续 Phase 2 / 3 可按需挂载：
  // asr: myOfflineAsrAdapter,
  // kws: myCustomFewShotKwsAdapter,
});

// 任意分块大小的 16 kHz Mono Float32 PCM（范围 [-1, 1]）
const events = await pipeline.feedPcm(pcmFloat32Chunk);
for (const ev of events) {
  if (ev.type === 'turn_end') {
    console.log('收句触发:', ev.decision.reason, '音频采样数:', ev.audio.length);
  }
}

await pipeline.dispose();
```

## 运行验收测试

```powershell
cd packages/kvoice-runtime
npm install
npm test
```
