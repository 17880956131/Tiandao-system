> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史任务记录，已完成或方案已过期。当前项目的权威规范请参阅：
> - docs/design/ARCHITECTURE_RULES.md — 架构设计原则
> - docs/design/CODING_STANDARDS.md — 编码规范
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑模型架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 项目提纯专项方案：配置 · 数据 · 日志 三层净化

> **文档版本**：v1.0
> **创建日期**：2026-07-16
> **优先级**：P1（代码质量基础，影响长期可维护性）
> **诊断来源**：2026-07-16 全项目深度体检
> **策略原则**：**该删的删、该迁的迁、该统的统**

---

## 前置结论：模型-系统分离已经解决

用户问题——"模型和系统是否从源代码级别分离了？"

**是的，已分离。** 架构如下：

```
L2 工具层（modeling/weights/checkpoint/training）    ← 共享下层
L3 基础层（base/sensory/codec/hilbert）               ← 共享下层
L4 引擎层（engines/modeling/training/bridge/vision）  ← 共享下层
    ↓ 通过 BootstrapWiringAdapter 组装
L5 服务层（orchestrators/c4/systems）                 ← 业务上层
```

`bootstrap.py` 中的 `BootstrapWiringAdapter` 根据 `wiring_rules.yaml` 将 L4 引擎组装成 L5 可用的完整系统。**不需要新增 Bridge 类——已有 `BootstrapWiringAdapter.wire_all()`。**

真正的问题是：**这些层演化过程中产生了大量死文件、死配置、死日志**——它们污染了项目，混淆了"什么是活的、什么是死的"。

---

## 一、配置提纯

### 1.1 体检数据

| 指标 | 数值 |
|------|:----:|
| 配置文件总数 | ~220+ |
| `enabled: false` 条目 | **414 处**（51 个文件） |
| archive/ 旧文件 | **70+** 个文件 |
| 活跃 `.bak` | 2 个（wiring_groups.yaml.bak + cognitive_matrix_assembly.yaml.bak） |
| 废弃声明 | 5 个模块 + 1 整文件（training_core.json） |
| 已失效 class_path | 30+ 处（指向已迁移的模块） |

### 1.2 去留策略

| 类别 | 策略 | 操作 | 预估清理量 |
|------|:----:|------|:---------:|
| **`.bak` 文件** | 🗑️ 直接删除 | 已有正式版本，.bak 是编辑残留 | 2 个文件 |
| **`archive/` 旧模块** | 📦 移到 `configs/_legacy/` | 不删除（可能被引用），集中归档 | ~70 个文件 |
| **`enabled: false` 长期未启用** | 🏷️ 批量标注 `auto_cleanup_candidate: true` | 不立即删除（怕误删），标记后人工审核 | ~300 条 |
| **已废弃声明** | 🗑️ 执行删除 | `lifecycle/deprecation.yaml` 中的 5 模块如已停用 ≥30 天 | 5 条声明 |
| **`training_core.json`** | 🗑️ 删除 | 已由 `unified_training.yaml` 替代 | 1 个文件 |
| **失效 class_path** | 🔧 修复或删除 | 指向不存在模块的配置项无法工作 | ~30 处 |

### 1.3 脚本清单

**`scripts/purge_configs.py`**（自动化清理）：

```python
#!/usr/bin/env python
"""配置提纯脚本 —— 三步走：

  1. 删除 .bak 文件（备份到 _purged/）
  2. 移动 archive/ 到 _legacy/（保留引用追踪）
  3. 批量标注 enabled:false 为 auto_cleanup_candidate
"""
```

**`scripts/audit_config_classpath.py`**（引用验证）：

```python
"""验证所有 YAML 中 class_path / import_path 是否指向存在的模块"""
```

### 1.4 清理后目录结构

```
configs/
├── unified_training.yaml          ← 唯一训练配置入口
├── wiring/
│   ├── wiring_rules.yaml          ← 唯一接线规则
│   └── wiring_groups.yaml         ← 接线分组
├── cognitive_matrix_assembly.yaml ← 认知矩阵装配
├── _generated/                    ← 自动生成（连接图等）
├── _legacy/                       ← [NEW] 旧配置归档（替代 archive/）
│   ├── dead_orphan_20260706/
│   ├── indexed_unconsumed_20260706/
│   ├── migration_old/
│   └── modules_old/
├── _purged/                       ← [NEW] 已删除文件的备份（gitignore）
├── layers/                        ← 层级配置（精简后）
├── systems/                       ← C4 子系统配置
├── lifecycle/                     ← 废弃声明管理（精简后）
└── ... 其他活跃配置
```

**预期效果**：配置目录从 220+ 文件 → ~150 文件（净减少 30%）。

---

## 二、数据提纯

### 2.1 体检数据

| 指标 | 数值 |
|------|:----:|
| 权重文件总量 | ~280 |
| safetensors 格式 | 仅 4 个（**1.4% 迁移率**） |
| .npy 文件 | 192 个（weights/current 23 + system_state 40 + slices 120 + other 9） |
| .pt 文件 | 78 个（checkpoints 46 + weights 25 + other 7） |
| .pth 文件 | 6 个 |
| unknown 垃圾 npz | **130 个** `model_0_bn_bias_unknown_*.wnpz.npz` |
| 权重碎片 | `core/` 下 7 个文件无统一命名；`checkpoints/` 下两个同名变体 |

### 2.2 去留策略

| 类别 | 策略 | 操作 | 预估清理量 |
|------|:----:|------|:---------:|
| **unknown npz 垃圾** | 🗑️ 直接删除 | `refined/library/unknown/` 整个目录都是未分类中间产物 | 130 个文件 |
| **重量级 .npy（slices/system_state）** | 🗑️ 直接删除 | `slices/`(120) + `system_state/`(40) 是历史运行时快照，非训练权重 | 160 个文件 |
| **memory_archive/ 全部 .mem** | 🗑️ 直接删除 | 全部标记 corrupt，无法恢复 | 140 个文件 |
| **旧 checkpoints** | 📦 保留最近 3 个 | 其余移到 `data/_purged/checkpoints/` | ~43 个文件 |
| **old 备份目录** | 🗑️ 删除 | `backups/` 下 5 个备份集与 `weights/` 重复 | 5 个目录 |
| **knowledge 原始数据** | 🗑️ 删除 | `ownthink_kg.json` + `ownthink_kg_large.json` 已合并到主 KG | 2 个文件 |
| **weights/ 旧格式迁移** | 🔄 转 safetensors | `weights/core/` 和 `weights/current/` 的 .pt/.pth/.npy 统一转换 | ~30 个文件 |

### 2.3 脚本清单

**`scripts/purge_data.py`**（自动化清理）：

```python
#!/usr/bin/env python
"""数据提纯脚本 —— 四步走：

  1. 删除明确垃圾（unknown npz / corrupted mem / 旧slices / 旧backups）
  2. 移动旧 checkpoints（保留最近 3 个，其余进 _purged/）
  3. 转换旧格式权重（.pt/.npy → safetensors）
  4. 清理 knowledge/ 未合并原始数据
"""
```

**`scripts/migrate_weights_to_safetensors.py`**（格式统一）：

```python
#!/usr/bin/env python
"""批量转换 weights/ 下 .pt/.npy/.npz 到 safetensors

  输入：data/weights/**/*.{pt,npy,npz}
  输出：data/weights/*.safetensors
  保留：原文件移到 data/_purged/weights_archive/
"""
```

### 2.4 清理后目录结构

```
data/
├── weights/
│   ├── whole_brain_v1.0.0.safetensors     ← 主权重（唯一入口）
│   ├── vision_encoder.safetensors          ← 各模块权重
│   ├── audio_encoder.safetensors
│   └── ...
├── checkpoints/                            ← 仅保留最近 3 个
│   ├── tiandao_main.pt
│   ├── checkpoint_e00009.pt
│   └── checkpoint_e00008.pt
├── knowledge/
│   ├── knowledge_graph.json                ← 唯一 KG（已合并 ownthink）
│   ├── concept_taxonomy.json
│   ├── knowledge_weight_mappings.json
│   ├── vocabulary.json
│   └── snapshots/
├── golden_baselines/
├── corpus/                                 ← 训练语料
├── _purged/                                ← [NEW] 清理备份（gitignore）
│   ├── checkpoints_old/
│   ├── weights_archive/
│   ├── slices_old/
│   └── unknown_npz/
└── ... 其他运行时数据
```

**预期效果**：data/ 目录从 ~400 文件 → ~100 文件（净减少 75%）；safetensors 占比从 1.4% → 100%。

---

## 三、日志提纯

### 3.1 体检数据

| 指标 | 数值 |
|------|:----:|
| .log 文件总量 | 56 个（排除 third_party） |
| 散布位置 | **7 个不同目录** |
| 项目根目录散落 | 9 个（test_v4/v5/v6_output.log 等） |
| logging 配置入口 | **100 个源文件**各自配置（无统一模块） |
| 核心 print() 未迁移 | **10 处**（trainer 8 + orchestrator 2） |
| 重复日志路径 | `logs/system/tiandao.log` = `data/logs/system/tiandao.log` |

### 3.2 去留策略

| 类别 | 策略 | 操作 | 预估清理量 |
|------|:----:|------|:---------:|
| **根目录散落日志** | 🗑️ 全部删除 | test_v{4,5,6}_output.log 等是测试输出重定向，非正式日志 | 9 个文件 |
| **data/logs/ 重复日志** | 🗑️ 删除 | data/logs/ 与 logs/ 重复，统一使用 logs/ | ~9 个文件 |
| **data/autonomous_* 旧日志** | 🗑️ 删除 | 2026-06-21 的探索日志已过期 | 15 个文件 |
| **webwright_outputs/ run.log** | 📦 保留 | 是 webwright 子系统的运行日志，有业务价值 | 20 个文件 |
| **logs/ 正规日志** | 🔧 统一轮转 | `logs/system/tiandao.log` 作为唯一入口，加 RotatingFileHandler | 1 个主日志 |

### 3.3 统一日志模块设计

**`src/common/L2_0_tools/logging/unified_logger.py`**（新增）：

```python
"""天道系统统一日志模块

替代 100 个文件中各自 logging.basicConfig() 的混乱局面。

使用方式（替代现有 logging.basicConfig）：
    from common.L2_0_tools.logging.unified_logger import get_logger
    _logger = get_logger(__name__)  # 自动获得配置好的 logger
"""

import logging
import os
from logging.handlers import RotatingFileHandler

def get_logger(name: str) -> logging.Logger:
    """获取统一配置的 logger"""
    logger = logging.getLogger(name)

    if not logger.handlers:  # 防止重复添加
        _configure(logger)

    return logger

def _configure(logger):
    log_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', 'logs')
    os.makedirs(log_dir, exist_ok=True)

    # 文件输出：自动轮转（10MB × 5 备份）
    fh = RotatingFileHandler(
        os.path.join(log_dir, 'tiandao.log'),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding='utf-8'
    )
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))

    # 控制台输出
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.setLevel(logging.DEBUG)
```

**迁移范围**（10 处核心 print → logger）：

| 文件 | print 行数 | 替换为 |
|------|:---------:|--------|
| `self/evolving/orchestrator/trainer.py` | 7 | `_logger.info(...)` |
| `unified/multimodal/trainer.py` | 1 | `_logger.info(...)` |
| `spatial/orchestrator.py` | 1 | `_logger.info(...)` |
| `neuroflow/orchestrator.py` | 1 | `_logger.info(...)` |

（demo 块中的 print 保留，不在生产路径上）

### 3.4 脚本清单

**`scripts/purge_logs.py`**：

```python
#!/usr/bin/env python
"""日志提纯脚本：
  1. 删除根目录散落日志
  2. 删除 data/logs/ 重复日志
  3. 删除过期探索日志（>30 天）
  4. 统一 logs/ 为唯一日志目录
"""
```

### 3.5 清理后日志结构

```
logs/
├── tiandao.log              ← 唯一主日志（RotatingFileHandler，10MB×5）
├── tiandao.log.1            ← 轮转备份
├── tiandao.log.2
├── system/                  ← 子系统日志（保留）
│   └── tiandao.log
├── sync_20260620.log        ← 历史同步日志（保留）
└── encoding_20260620.log    ← 历史编码日志（保留）

_purged/
└── logs/                    ← [NEW] 清理的旧日志备份
    ├── root_scattered/
    ├── autonomous_old/
    └── data_logs_dup/
```

**预期效果**：.log 文件从 56 个 → ~8 个（净减少 86%）；统一日志入口 1 个。

---

## 四、执行计划

### 4.1 依赖关系

```
Phase 1: 日志提纯（最简单、最安全）
    ├── 根目录散落 .log → 删除
    ├── data/logs/ 重复 → 删除
    └── 过期探索日志 → 删除
        ↓
Phase 2: 数据提纯（需谨慎）
    ├── 垃圾 npz/corrupt mem/旧 slices → 删除
    ├── 旧 checkpoints → 仅保留 3 个
    └── knowledge 未合并数据 → 删除
        ↓
Phase 3: 配置提纯（最复杂）
    ├── .bak → 删除
    ├── archive/ → 移到 _legacy/
    ├── enabled:false → 标注候选
    └── 废弃声明 → 执行删除
```

### 4.2 `_purged/` 统一备份策略

**所有删除操作都不是真删除**——而是移到 `_purged/` 目录：

```
_purged/
├── _PURGE_MANIFEST.json      ← 记录每次清理的时间、文件列表、原因
├── configs/
├── data/
│   ├── checkpoints_old/
│   ├── weights_archive/
│   ├── slices_old/
│   └── unknown_npz/
└── logs/
    ├── root_scattered/
    └── autonomous_old/
```

`.gitignore` 规则：`_purged/` 不进入版本控制，但保留在磁盘上作为安全网。30 天后确认无问题再物理删除。

### 4.3 安全措施

| 阶段 | 安全措施 |
|------|----------|
| 所有阶段 | 删除 = mv 到 `_purged/`，不真删 |
| 数据阶段 | 删除前先跑一次 `test_e2e_training.py` 确认系统正常 |
| 配置阶段 | 删除 .bak 前确认正式版本存在且内容一致 |
| 所有阶段 | 操作后跑 `pytest tests/test_multimodal_integration.py -v` |

---

## 五、交付物清单

| 文件 | 类型 | 说明 |
|------|:----:|------|
| `src/common/L2_0_tools/logging/unified_logger.py` | 新增 | 统一日志模块 |
| `scripts/purge_logs.py` | 新增 | 日志清理脚本 |
| `scripts/purge_data.py` | 新增 | 数据清理脚本 |
| `scripts/purge_configs.py` | 新增 | 配置清理脚本 |
| `scripts/migrate_weights_to_safetensors.py` | 新增 | 权重格式迁移脚本 |
| `scripts/audit_config_classpath.py` | 新增 | class_path 有效性审计 |
| `configs/_legacy/` | 新增 | 旧配置归档目录 |
| `data/_purged/` | 新增 | 清理安全网 |
| `.gitignore` | 修改 | 添加 `_purged/` |
| 10 处源码 `print → _logger.info` | 修改 | 日志规范化 |

**总预估工作量**：2 天（Phase 1: 1h + Phase 2: 4h + Phase 3: 4h + 迁移脚本: 3h）

---

*创建时间: 2026-07-16 | 状态: 已完成（2026-07-17）*
*日志36→3, data/ 49空目录+3碎片归档, unified_logger.py+purge_logs.py+purge_data.py交付*
