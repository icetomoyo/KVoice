# Google Colab 一键训练指南（`KVoice-ASR-Nano`）

所有重 GPU 教师批量打标与蒸馏训练统一运行在 **Google Colab（推荐 A100 40GB/80GB 或 L4）**，彻底释放本地工作站显卡。

## 无头 SSH / Agent 托管运行约定

在免密 Mac（`icetomoyo@192.168.1.249`）上通过无头 SSH 操作 `google-colab-cli` 时，**一律使用 `--auth=adc`**（走 Application Default Credentials，绕开 macOS Keychain 非交互锁）：

```bash
colab --auth=adc sessions
colab --auth=adc usage
colab --auth=adc new --gpu A100 -s kvoice-asr-nano
# 训练完毕务必释放 VM 节省计算单元：
colab --auth=adc stop -s kvoice-asr-nano
```

## 3 步开跑（浏览器方式）

1. **推送代码到 GitHub `main`**（`git push origin main`）。
2. **一键在 Google Colab 打开本笔记本**：
   - 直达链接：https://colab.research.google.com/github/icetomoyo/KVoice/blob/main/experiments/asr/colab/kvoice_asr_nano_colab.ipynb
   - 菜单选择 **`代码执行程序 → 更改运行时类型 → A100 GPU`**（积分充足首选 A100，性价比次选 L4）；
   - 按需调整第 1 个表单单元的参数：
     - `KEEP_DECODER_LAYERS = 12`（默认主规格 `391.9M` 参数，导出 INT8 Enc + INT4 Dec 约 `~280 MB`，比 Cohere 494 MB 小 43%）
     - `AISHELL1_SPEAKERS = 60`（约 22,000 条中文 ~28h；A100 积分充足可直接拉到 `120` 说话人 ~55h 中文！）
3. **点击 `全部运行（Run All）`**：
   - 教师伪标签与 Stage 1 / Stage 2 最佳检查点自动持久保存到 Google Drive `/MyDrive/KVoice-ASR-Nano/`，断连重开自动断点续跑；
   - 跑完后最后一个单元会自动打印 **400 条冻结盲测集 vs Cohere 2.0 Nano（`8.24%` / `ASCEND 32.83%`）的正面成绩单**；达标后把 Google Drive 里的 `runs/nano_12L_s2/best/` 下载回本地，即可进入 **Step 2.3 纯 ONNX 导出 + `@kvoice/runtime` 集成**（本地仅跑纯 CPU 导出与校验，不碰本机显卡）。
