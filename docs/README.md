# KVoice 设计与研究入口

KVoice 面向 **KBot** 及自托管离线语音应用，包含两条并行演进的能力主线：
1. **本地离线自研语音前端链条与 `@kvoice/runtime`**（核心推进中）：覆盖 VAD（内置 MIT Silero VAD）、KWS 唤醒词、Turn Detection（[`kvoice-turn-hybrid`](../README.zh-CN.md) v0.2.1 已生产就绪）、Offline-on-Turn 中英混说 ASR，统一收口为零 Python Node ESM 运行时。
2. **统一 OpenAI Audio HTTP 语音网关规范**（可选外层服务壳）：用同一套 HTTP 接口路由本机模型、局域网服务与显式授权云端上游。

| 建议阅读顺序 | 内容 |
|---|---|
| [1. 全链路自研蓝图（M0–M3）](design/speech-chain-blueprint.md) | 通用离线语音前端架构、`@kvoice/runtime` 契约与分阶段门禁 |
| [2. `KVoice-ASR-Nano` 规格与基线实测](design/kvoice-asr-nano.md) | 400 条公开冻结集四家同题实测对比 + `Qwen3-ASR-0.6B` 中英专精裁剪蒸馏方案 |
| [3. 数据与模型合规政策（DATA_POLICY）](compliance/DATA_POLICY.md) | 零 SA / 零 NC / 标准 OSI 铁律、`.venv-teacher` 隔离与白/黑名单（[registry.json](compliance/registry.json)） |
| [4. 离线 ASR 前沿与成熟方案调研](research/asr-distillation-and-architectures.md) | 非自回归/跳帧架构、Qwen3-ASR/FireRedASR2 教师蒸馏与语料许可审计 |
| [5. 轮次检测原始训练设计](research/turn-detection-training.md) | 已落地的 `kvoice-turn-hybrid` A/B 路线研究与验收口径 |
| [6. OpenAI Audio 网关调研与架构](research/waav-and-local-speech.md) | [产品与网关架构](design/architecture.md) · [HTTP 契约](design/openai-audio.md) · [初始交接顺序](handoff.md) |
