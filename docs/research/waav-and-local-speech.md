# WaaV 已经能自托管，KVoice 还值得做什么？

2026-12-17 · 桌面调研，核读源码与官方文档。WaaV 固定在 1.4.0，其他未标版本的链接指向上游滚动文档。本轮无安装、压测或供应商联调。

**结论**　WaaV 已能独立运行，并把标准音频请求路由到用户自己的服务。KVoice 值得验证的增量是让普通用户从一台没有语音服务的电脑开始，离线跑通中文识别和合成，也能复用已有私有协议服务。已有标准服务的用户可以直接接入客户端。参见 [WaaV 独立模式源码](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/state/mod.rs#L164-L282)、[sherpa-onnx 本地推理接口](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/c-api/c-api.h#L999-L1061)。

## 1. 拆开看“本地部署”

| 用户的实际目标 | 上游可核实的能力 | 给 KVoice 的启发 |
|---|---|---|
| 网关在自己的机器上启动 | WaaV 发布 Linux x86_64 和 aarch64 包与容器。未配置 Bud 控制面时可独立启动。[发行页](https://github.com/BudEcosystem/WaaV/releases/tag/1.4.0) · [启动逻辑](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/main.rs#L515-L560) | 自托管网关仍可能调用云端，需要单独说明数据去向 |
| 已运行一个兼容服务，想统一入口 | 独立模式解析启用 `openai_compatible` 的别名。ASR、TTS 可分别绑定上游地址。自托管转写有文件转发分支，合成使用兼容接口。[别名解析](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/state/mod.rs#L211-L282) · [ASR](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/handlers/openai_audio.rs#L2823-L2899) · [TTS](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/core/tts/self_hosted.rs#L1-L53) | 若只需要代理兼容服务，先用现成方案 |
| 已运行原生 FunASR WS、CosyVoice 或 GPT-SoVITS | 这些入口分别涉及双遍终稿、表单和音频样本、参考音频路径等差异。详见下文上游源码。WaaV 清单中阿里云的 CosyVoice 指 DashScope。[提供商清单](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/docs/SUPPORTED_PROVIDERS.md#L144-L151) | 优先验证私有协议适配，区分本地模型与同名云 API |
| 一台新电脑，无服务，断网也能用 | sherpa-onnx 提供离线识别和合成。C API 有 SenseVoice、FunASR Nano 和 VITS 配置。[项目支持范围](https://github.com/k2-fsa/sherpa-onnx) · [识别配置](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/c-api/c-api.h#L1139-L1158) · [合成配置](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/c-api/c-api.h#L2532-L2554) | 做可单独安装的推理包，连同字典、分词器、音色清单离线导入。另测体积、速度和授权条件 |

## 2. WaaV 最值得读的代码

| 关注点 | 已核实的实现 | 取舍建议 |
|---|---|---|
| 统一接口 | [路由表](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/routes/api.rs#L77-L111)注册合成、转写、翻译，限制上传体积。[HTTP 处理器](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/handlers/openai_audio.rs#L1-L12)分开处理协议映射与实际 I/O | 先实现转写、合成，独立测试字段映射与错误语义 |
| 模型别名 | [Alias Registry](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/core/alias/mod.rs#L13-L32)由管理员定义，客户端传名字 | 名字绑定用途、地址、凭据引用与允许的数据范围，避免请求自带目的地 |
| 调度与恢复 | [合成请求链](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/handlers/openai_audio.rs#L241-L340)包含部署准入、重试和故障转移策略 | 学习准入与背压。首版请求单次投递，避免重复计费、重播或跨域传输 |
| 插话 | [duplex.rs](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/core/interaction/duplex.rs#L1-L24)处理降低音量、暂停、恢复及回声。[floor.rs](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/core/interaction/floor.rs#L1-L14)跟踪已播内容 | KBot 持有本地扬声器，适合借鉴这套交互。KVoice 做可取消的合成和及时停止下发 |
| 协作与确认 | [交互模块](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/core/interaction/mod.rs#L1-L10)是按需启用的 WebSocket 会话功能。[任务机](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/src/core/interaction/tasks.rs#L1-L8)管理后台任务、修订、工具确认 | 仅调用两个 HTTP 音频端点无需启动这套对话逻辑。KBot 已有任务身份、授权与电脑操作权，保持唯一决策方 |

供应商覆盖数只作线索。[README](https://github.com/BudEcosystem/WaaV/blob/1.4.0/README.md#L205-L222)与[详细清单](https://github.com/BudEcosystem/WaaV/blob/1.4.0/gateway/docs/SUPPORTED_PROVIDERS.md)统计单位和更新节奏不同。供应商名、语音接口数、实时通话支持数与真正通过客户端契约的组合应分别统计。KVoice 应发布逐项验证的兼容表。

## 3. 其他项目能省下哪些工作

| 项目 | 依据与适用场景 |
|---|---|
| [FunSpeech](https://github.com/zaigie/FunSpeech) | 网关与各模型服务分离，提供 OpenAI Audio 和 WebSocket。复用已有 GPU 服务、隔离 Python 依赖时优先做对照。其架构图标注同网关 TTS 单选 |
| [voicemux](https://github.com/dotCipher/voicemux) | 小型路由层，已有别名与本地、云端组合。看[提供商实现](https://github.com/dotCipher/voicemux/blob/main/src/providers.rs)区分通用兼容接入和专门协议转换 |
| [LocalAI 转写](https://localai.io/docs/models/capabilities/audio/audio-to-text/)与[语音合成](https://localai.io/docs/models/capabilities/audio/text-to-audio/) | 多后端本地推理、音色发现都已有先例。作为独立本地服务基线，也可直接用作上游。音色发现按扩展能力处理 |
| [FunASR 官方兼容服务](https://github.com/modelscope/FunASR/blob/main/examples/openai_api/README_zh.md) | [服务源码](https://github.com/modelscope/FunASR/blob/main/funasr/bin/_server_app.py)已经提供兼容转写路由，含 SenseVoice 与 Fun-ASR-Nano。该部署先走通用兼容上游，省去专用适配器 |

## 4. 真正需要转换的地方

- **FunASR WebSocket**　[官方协议](https://github.com/modelscope/FunASR/blob/main/runtime/docs/websocket_protocol_zh.md)区分在线临时结果与离线修正。示例与说明对部分 `is_final` 值表述不一致。固定实际服务版本录制非敏感测试样本，按模式与分段号归并，覆盖多段、重复、晚到、断连。不能把第一个非空包当整句。
- **CosyVoice**　[原生 FastAPI 示例](https://github.com/QwenAudio/CosyVoice/blob/main/runtime/python/fastapi/server.py#L36-L54)按模式接收说话人或参考音频表单并输出音频字节。先测有预设说话人的版本。确定采样率、声道、样本编码后再封 WAV，响应分块不能证明模型具备增量合成。
- **GPT-SoVITS**　[原生 API v2](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py)要求参考音频路径、语言等参数。[轻量桥接示例](https://github.com/Horizon14289/gpt-sovits-openai-bridge/blob/main/bridge.py)可参考字段映射。只让客户端选已授权的音色 ID，路径由真正运行模型的主机解释。
- **公共接口**　按 OpenAI 官方[转写](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create/)与[合成](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create/)核对最低兼容范围。合成默认格式是 MP3，只有 WAV 的实现需要明确兼容边界。

## 5. 未证实

本轮没有验证 WaaV 在指定局域网的网络策略、全部供应商组合、原生 FunASR WS 或 GPT-SoVITS 支持情况。未实测 DGX Spark 容器、CPU 识别实时率、音质、冷启动、插话停音或三端打包。项目代码许可证、模型权重、音色的可再分发性必须逐项确认。本文不作性能或可分发性承诺。

## 6. 未解问题

1. 在同一台 CPU 设备上，已有 WaaV 加外部推理服务与 KVoice 可选推理包，哪条路径能减少安装步骤、常驻内存和故障恢复成本？
2. 哪一个中文离线合成模型和音色能同时满足可分发、听感、首音和体积要求？
3. 原生服务的取消究竟能停止计算，还是只能停止结果交付？应按版本公布。
4. 在接入同一组客户端后，复用 WaaV 加独立适配器是否足够？决策方法见[交接计划](../handoff.md)。
