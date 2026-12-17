# KVoice 的 OpenAI Audio HTTP 兼容范围

草案。目标是能用普通 OpenAI 客户端调用的语音子集。上游参考为 OpenAI [转写接口](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create/)与[合成接口](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create/)。语言识别、语速、音色和流式能力依具体模型而定。

## 必须支持的两条请求

Base URL 示例为 `http://127.0.0.1:7864/v1`，调用方只追加相对路径。以下 curl 为契约示例，项目尚未提供可启动的服务。

### POST /v1/audio/transcriptions

```sh
curl --fail --max-time 30 http://127.0.0.1:7864/v1/audio/transcriptions \
  -F 'model=local-asr' -F 'language=zh' \
  -F 'file=@sample.wav;type=audio/wav'
```

- 必填 multipart 的 `model` 与 `file`。最低支持单声道 16 kHz PCM16 WAV。校验实际文件头、采样、长度及解码上限。其他容器按能力公布。
- `language` 可选，省略时由后端按已声明能力处理。成功返回 `application/json`，例如 `{"text":"帮我看看本月的回款。"}`。支持省略 `response_format` 或显式 `json`。
- 成功静音可返回空字符串。缺字段、服务异常、超时、仅收到临时结果都不得伪装成静音。保留原意，默认不调用额外 LLM 润色。标点与数字规范化按模型能力记录。
- 对双遍 WS 服务，按分段顺序收集修正后的结果。一次 HTTP 只交付一次终稿。历史临时稿不得与修正版重复拼接。

### POST /v1/audio/speech

```sh
curl --fail --max-time 30 http://127.0.0.1:7864/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-tts","input":"正在核对本月回款。","voice":"zh-01","response_format":"wav","speed":1.0}' \
  --output preview.wav
```

- 必填 `model`、非空 `input`、字符串 `voice`。音色按模型解析。可选 `speed` 默认 1.0。模型无法落实非默认语速时明确报错。
- 成功返回可解码且有样本的音频。WAV 对应 `audio/wav`，MP3 对应 `audio/mpeg`。兼容档要求省略格式时返回 MP3，显式请求 WAV 时返回 WAV。若首个实验包只支持 WAV，要求显式传 `response_format=wav` 并标注有限兼容，不能静默返回错误格式。
- 原生 PCM 先依据后端声明的实际采样率与采样格式组装。完整 WAV 可先有界缓冲再写头。支持增量的路由另测首个可解码音频，HTTP 分块本身不代表流式推理。
- KVoice 不调用扬声器，客户端负责播放、音量、试听和停止。服务端确认已接收文本或只返回播放状态不构成成功。

### 兼容限度

最低契约不包含音频翻译、说话人分离、时间戳、长文件异步转写、音色克隆、Realtime 或双向语音通话。以后按独立能力加。可选 `GET /v1/models` 只暴露授权别名。音色列表可以借鉴 [LocalAI](https://localai.io/docs/models/capabilities/audio/text-to-audio/) 的 `GET /v1/audio/voices?model=…`，作为服务扩展，客户端必须可手填 ID。基础调用不依赖发现接口。

## 生命周期与故障

1. 回环模式可按本机配置免密。局域网需 HTTPS、授权凭据和显式允许的客户端。客户端 Bearer 仅用于访问本网关，不得转发到其他供应商。上游凭据按服务独立配置。
2. 处理顺序为验证类型和限额、解析授权别名、固定路由配置与截止时间、进入有界队列、执行、返回。请求只能使用登记的目的地。建议客户端总超时 30 秒，网关预算包含排队和冷启动并留出回传时间。大模型预热由管理操作完成。
3. 客户端断开时，移除未执行项、取消可取消的上游、作废输出。无法中止的推理继续占用真实容量至结束，结果丢弃。流已开始时终止连接并记录原因，不把 JSON 错误拼入音频。默认不重放、不切换目的地。
4. 生成不含敏感内容的请求 ID。常规日志仅记录关联 ID、非敏感路由编号、状态、字节数和阶段耗时。禁止记录音频、转写、待合成文本、凭据、参考样本及上游原始错误体。只读健康检查不发音频、不拉模型、不预热。

失败使用合适的 HTTP 状态及统一 JSON 结构，例如

```json
{"error":{"message":"Voice is unavailable for this model.","type":"invalid_request_error","param":"voice","code":"voice_unavailable"}}
```

| HTTP | 代表问题 | 建议客户端处理 |
|---|---|---|
| 400 / 413 / 415 | 参数无效、资源超限、输入格式不支持 | 展示需调整的字段，不重试原请求 |
| 401 / 403 | 认证失败、路由范围不允许 | 修改凭据或权限 |
| 404 | 当前用户没有可用的该模型别名 | 选择可用模型 |
| 429 / 503 | 队列已满、模型未就绪、依赖缺失 | 给出稍后重试或预热建议 |
| 502 / 504 | 上游返回异常、超过截止时间 | 展示错误，保留文字路径 |

## 兼容验收

以 curl、固定版本的 OpenAI SDK 和 KBot 三类消费者分别验证。KBot 允许 ASR 与 TTS 分别配置地址和密钥。必须覆盖一端正常另一端断开、客户端试听时取消、旧结果晚到、服务切换及两用户并发选不同音色。协议用例由人工构造或合成的非敏感样本驱动，真人体验另行记录。
