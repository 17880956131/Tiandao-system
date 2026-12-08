# P973 全量反扫 source_of_truth 覆盖评估

> 作者：天道系统 AI 助手（SubAgent，完全访问模式）
> 生成日期：2026-10-31；模型版本不可见（规则 U）
> 承接：P969 镜像补字段机制化。

## 脚本能力核实
- P969 `generate_auto_generated.py` = 给**现有镜像条目**补 source_of_truth=file（补字段），**非**从权威分片反扫重建。

## 覆盖统计（实查口径）
- 现行镜像 auto_generated_components.yaml = **1161 条，source_of_truth 覆盖 1161/1161（100%）**。
- 权威分片全量 module_id（P955 实测 2790）≠ auto_generated 镜像语义——镜像=自动生成条目子集，不是权威分片全集。

## 边界登记（不强行覆盖）
- 把 2790 权威分片全量并入镜像会**改变镜像语义/加载链**（__main__.py 消费的是 1161 子集），风险大。
- 全量权威分片反扫需多 schema 健壮扫描器（分片格式不一），登记后续专项；本项不硬推。

## 判据
- source_of_truth 覆盖镜像口径 = 100%（1161/1161）✅；registry 加载校验 PASS。
- 2790 全量覆盖=口径差异，登记不强行。

## 回退
- 零改动（P969 已落地覆盖镜像）；备份 backups/auto_generated_components.before_p969.yaml。
