# 上游 LICENSE 原始快照归档目录

按照 [DATA_POLICY.md](../DATA_POLICY.md) 第 1 节“先快照，后入库”铁律，任何外部数据集、预训练底座或教师模型在进入训练清单前，必须将上游原始 `LICENSE` 文件或官方协议页全文归档到本目录：

- 命名格式：`<source_id>.LICENSE.txt`（需与 [registry.json](../registry.json) 中的 `snapshot_file` 字段一致）
- 建议首行附上抓取日期、原始 URL 及对应仓库 commit / 数据集版本号，例如：

```text
# Source: https://www.openslr.org/33/
# Archived-At: 2026-12-23
# Version: AISHELL-1 (SLR33)
---
Apache License, Version 2.0 ...
```

运行门禁校验（强制核对快照存在）：

```powershell
python eval/kbot-nearfield-bench/compliance_gate.py --manifest <your_manifest.jsonl> --require-snapshots
```
