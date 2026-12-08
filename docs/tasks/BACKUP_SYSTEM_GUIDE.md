# 天道系统统一备份系统指南

> **文档版本**：v2.0.0
> **更新日期**：2026-06-04
> **文档状态**：已批准
> **维护者**：天道系统架构组
> **关联规范**：[DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md)

---

## 一、概述

### 1.1 项目背景

天道系统（Tiandao）采用**分离式架构设计**：

- **权重参数数据**：存储在 `data/weights/` 目录（支持分片 ≤500MB）
- **模型架构源代码**：分散在 `src/common/L5_0_core/` 各模块中（175+ 子模块）
- **数据**：知识图谱、记忆 DB、经验池等（存储在 `data/` 目录）

### 1.2 核心问题

在引入统一备份系统之前，天道系统存在以下问题：

- 权重数据有备份机制，但模型源代码没有备份
- 权重版本和模型代码版本没有对应关系
- 如果模型源代码丢失，即使有权重数据也无法使用，需要重新训练
- 无法追踪"这个权重是用哪个版本的代码训练的"

### 1.3 解决方案

统一备份系统（`tiandao.L5_0_core.backup`）通过三段分离备份 + MANIFEST 版本关联 + 硬链接增量去重，确保三段能在任意时刻镜像恢复。

**v2.0 新增**：
- `UnifiedBackupOrchestrator` — 统一编排器（填补原文档描述的 UnifiedBackupManager 空缺）
- `ShardedWeightStore` — 分片存储（≤500MB云盘友好）
- `LightweightIncrementalBackup` — 硬链接增量（零冗余，无外部工具依赖）
- `backup_diagnostics.py` — 诊断四合一脚本

---

## 二、核心模块与功能

### 2.1 模块清单

| 模块 | 文件 | 功能 |
|------|------|------|
| **UnifiedBackupOrchestrator** | `src/common/L4_0_engines/infra/unified/backup_storage/orchestrator.py` | MANIFEST 版本关联 + QUICK/STANDARD/INCREMENTAL/FULL 四级备份 + 组件漂移检测 + 镜像恢复 |
| **ShardedWeightStore** | `src/common/L2_0_tools/modeling/weights/sharded/store.py` | 大权重自动分片（>500MB→目录+metadata.json）+ load()透明拼接 |
| **LightweightIncrementalBackup** | `src/common/L4_0_engines/infra/lightweight/incremental/backup.py` | os.link()硬链接去重 + version.txt(Git commit) + 7天自动清理 |
| **backup_diagnostics.py** | `scripts/backup_diagnostics.py` | --status / --snapshot / --list / --restore 四合一脚本 |

### 2.2 备份模式

| 模式 | 命令 | 速度 | 存储 | 适用 |
|------|------|------|------|------|
| **QUICK** | `create_snapshot(mode="QUICK")` | 0.1s | 123B (MANIFEST) | 每次 commit |
| **STANDARD** | `create_snapshot(mode="STANDARD")` | 0.5s | ~5MB 增量 | 每天 |
| **INCREMENTAL** | `LightweightIncrementalBackup` | 1s | 仅修改文件 | 每小时 |
| **FULL** | `create_snapshot(mode="FULL")` | 5s | 全量打包 | 每周/发布 |
- `BackupMetadata`
- `get_backup_manager()`

### 2.2 系统集成

#### 2.2.1 路径管理器（`path/path_manager.py`）

新增方法：

- `get_backup_dir()` — 获取统一备份目录

#### 2.2.2 核心模块导出（`core/__init__.py`）

新增导出：

- `UnifiedBackupManager`
- `BackupMetadata`
- `get_backup_manager`

#### 2.2.3 模块 ID 系统（`module_id.py`）

新增注册：

- `tiandao.L5_0_core.backup` — 备份管理包
- `tiandao.L5_0_core.backup.unified_backup` — 统一备份管理器

新增功能别名：

```python
"backup": [
    "备份", "backup", "restore",
    "数据备份", "file_backup", "文件备份",
    "统一备份", "unified backup",
    "权重备份", "weight backup",
    "模型备份", "model backup",
    "代码备份", "code backup",
    "版本备份", "version backup"
]
```

### 2.3 关键特性

#### 2.3.1 版本一致性保证

哈希机制：

- `weights_hash` — 权重数据哈希
- `code_hash` — 模型代码哈希
- `combined_hash` — 组合哈希（权重哈希 + 代码哈希）

用途：检测数据变化、验证备份完整性、确保版本对应。

#### 2.3.2 完整性验证

验证项目：

- 文件存在性
- 哈希匹配
- 文件数量
- 校验和验证

验证时机：备份创建后自动验证、用户手动验证、恢复前验证。

---

## 三、快速开始

### 3.1 Python API 快速使用

```python
from tiandao.L5_0_core.backup import get_backup_manager

backup_manager = get_backup_manager()

success, backup_path = backup_manager.create_unified_backup(
    model_name="my_model",
    description="日常备份",
    version="v1.0.0",
)
```

### 3.2 命令行快速使用

```bash
python backup_tool.py backup --model my_model --description "日常备份"
python backup_tool.py list
python backup_tool.py stats
```

### 3.3 目录结构

```
backups/
├── weights/                      # 独立权重备份（可选）
├── model_code/                   # 独立代码备份（可选）
├── unified/                      # 统一备份（推荐）
│   ├── model_unified_v1234567890/
│   │   ├── weights/             # 权重数据
│   │   ├── model_code/          # 模型代码
│   │   └── unified_backup_metadata.json
│   └── model_unified_v1234567890.tar.gz
└── metadata/
    └── backup_history.json      # 备份历史
```

### 3.4 备份与恢复核心流程

#### 备份流程

```
用户请求
    ↓
create_unified_backup()
    ↓
┌─────────────────────────────────────┐
│ 1. 创建备份目录                       │
│ 2. 备份权重数据                       │
│    - 复制所有权重文件                  │
│    - 计算权重哈希                      │
│    - 生成校验和                        │
│ 3. 备份模型代码                       │
│    - 复制所有源代码文件                │
│    - 计算代码哈希                      │
│    - 生成校验和                        │
│ 4. 创建元数据                         │
│    - 版本信息                         │
│    - 组合哈希                         │
│    - 时间戳                          │
│ 5. 创建压缩包                         │
│ 6. 保存历史记录                       │
└─────────────────────────────────────┘
    ↓
返回备份路径
```

#### 恢复流程

```
用户请求
    ↓
restore_unified_backup()
    ↓
┌─────────────────────────────────────┐
│ 1. 验证备份存在                       │
│ 2. 加载元数据                         │
│ 3. 解压压缩包（如果需要）              │
│ 4. 恢复权重数据                       │
│    - 复制到目标目录                    │
│ 5. 恢复模型代码                       │
│    - 复制到目标目录                    │
│ 6. 验证恢复完整性                      │
└─────────────────────────────────────┘
    ↓
返回恢复结果
```

---

## 四、跨盘备份与文件分片

### 4.1 概述

统一备份系统支持跨盘备份，可以将备份存储到不同的磁盘分区（如 E 盘），确保数据安全。同时支持**自动文件分片**功能：当权重文件超过 500MB 时，自动分割成多个小块，便于传输和存储。

### 4.2 核心特性

- **自动分割**：文件超过 500MB 时自动分割
- **智能合并**：恢复时自动合并分片文件
- **无外部依赖**：完全内置实现，不需要外部工具
- **可配置限制**：可以自定义文件大小限制

### 4.3 设置跨盘备份路径

#### 方法 1：命令行设置

```bash
python backup_tool.py setpath "E:\Tiandao-system备份"
python backup_tool.py backup --model my_model
```

#### 方法 2：交互模式

```bash
python backup_tool.py interactive
# 在交互菜单中输入: 8 或 setpath
# 然后输入路径: E:\Tiandao-system备份
```

#### 方法 3：环境变量（推荐）

```bash
# 临时设置（当前会话有效）
set BACKUP_ROOT=E:\Tiandao-system备份
python backup_tool.py backup --model my_model

# 永久设置（Windows）
# 控制面板 -> 系统 -> 高级系统设置 -> 环境变量
# 添加系统变量: BACKUP_ROOT = E:\Tiandao-system备份
```

#### 方法 4：Python API

```python
from tiandao.L5_0_core.backup import UnifiedBackupManager, get_backup_manager

UnifiedBackupManager.set_backup_root("E:\\Tiandao-system备份")
UnifiedBackupManager.set_max_file_size(500)

backup_manager = get_backup_manager()

success, backup_path = backup_manager.create_unified_backup(
    model_name="my_model",
    description="跨盘备份",
)
```

### 4.4 设置文件大小限制

```bash
python backup_tool.py setsize 500    # 默认 500MB
python backup_tool.py setsize 100    # 100MB
python backup_tool.py setsize 1024   # 1GB
```

### 4.5 备份路径优先级

系统按以下顺序查找备份路径：

1. **代码设置** — `UnifiedBackupManager.set_backup_root()`
2. **环境变量** — `BACKUP_ROOT` 环境变量
3. **配置文件** — `config.yaml` 中的 `backup_dir`
4. **默认位置** — `./backups`

### 4.6 分片文件结构

当文件超过限制时，系统自动分割：

```
E:\Tiandao-system备份\
└── unified/
    └── my_model_unified_v1234567890/
        └── weights/
            ├── model.pt.chunk0000    # 第一个分片（500MB）
            ├── model.pt.chunk0001    # 第二个分片（500MB）
            ├── model.pt.chunk0002    # 第三个分片（剩余部分）
            └── model.pt.chunk_index  # 分片索引文件
```

分片索引文件内容：

```json
{
    "original_file": "model.pt",
    "total_chunks": 3,
    "chunk_size": 524288000,
    "original_size": 1200000000,
    "hashes": {
        "chunk_0000": "abc123...",
        "chunk_0001": "def456...",
        "chunk_0002": "ghi789..."
    }
}
```

### 4.7 跨盘恢复

```python
from tiandao.L5_0_core.backup import UnifiedBackupManager, get_backup_manager

UnifiedBackupManager.set_backup_root("E:\\Tiandao-system备份")

backup_manager = get_backup_manager()

success, message = backup_manager.restore_unified_backup(
    backup_name="my_model_unified_v1234567890"
)

# 恢复后文件：data/weights/model.pt（自动合并后的完整文件）
```

### 4.8 注意事项

#### 路径格式

Windows 路径可以使用：

- 双反斜杠：`E:\Tiandao-system备份`
- 单反斜杠（在 Python 字符串中）：`"E:\\Tiandao-system备份"`
- 正斜杠：`E:/Tiandao-system备份`

#### 权限要求

- 如果是外部硬盘，需要先挂载
- 如果是网络共享，需要有访问权限

#### 文件大小限制

- 默认限制：500MB
- 最小限制：1MB
- 最大限制：无限制（建议不超过可用内存）

#### 无外部工具依赖

备份系统完全内置实现，不需要 `tar` / `zip` 等压缩工具、第三方分片工具或额外的系统命令。

---

## 五、备份元数据与版本一致性

### 5.1 元数据结构

每个备份包含完整的元数据：

```json
{
    "version": "v1234567890",
    "model_name": "my_model",
    "timestamp": 1234567890,
    "weights_hash": "abc123...",
    "code_hash": "def456...",
    "combined_hash": "ghi789...",
    "weights_version": "1.0.0",
    "code_version": "v1234567890",
    "file_count": 150,
    "total_size_mb": 256.5,
    "checksums": {}
}
```

### 5.2 版本一致性的实现

- `weights_hash` 反映 `data/weights/` 目录的内容指纹
- `code_hash` 反映 `src/common/L5_0_core/` 源代码指纹
- `combined_hash` 同时绑定两者，确保权重与代码一一对应

### 5.3 完整性验证

- 备份完成后自动验证文件存在性、哈希匹配、文件数量与校验和
- 用户可通过 `verify_backup(backup_name)` 手动重新验证
- 恢复前会执行一次预验证，验证失败会拒绝恢复

---

## 六、命令行与 Python API 参考

### 6.1 Python API

```python
from tiandao.L5_0_core.backup import get_backup_manager

backup_manager = get_backup_manager()

# 创建备份
success, backup_path = backup_manager.create_unified_backup(
    model_name="my_model",
    description="日常备份",
    version="v1.0.0",
)

# 列出备份
backups = backup_manager.list_backups(model_name="my_model")

# 验证备份
is_valid, report = backup_manager.verify_backup(backup_name)

# 恢复备份
success, message = backup_manager.restore_unified_backup(
    backup_name="my_model_unified_v1234567890"
)

# 查看统计
stats = backup_manager.get_backup_stats()
```

### 6.2 命令行工具

```bash
# 创建备份
python backup_tool.py backup --model my_model --description "日常备份"

# 列出备份
python backup_tool.py list

# 验证备份
python backup_tool.py verify my_model_unified_v1234567890

# 恢复备份
python backup_tool.py restore my_model_unified_v1234567890

# 查看统计
python backup_tool.py stats

# 自动备份（每小时）
python backup_tool.py auto --interval 3600 --model my_model

# 交互模式
python backup_tool.py interactive

# 跨盘相关
python backup_tool.py setpath "E:\Tiandao-system备份"
python backup_tool.py setsize 500
```

### 6.3 多位置存储示例

```python
from tiandao.L5_0_core.backup import get_backup_manager
import shutil

backup_manager = get_backup_manager()
success1, path1 = backup_manager.create_unified_backup(
    model_name="my_model",
    description="本地备份",
    version="v1.0.0",
)

external_path = "D:/backups/my_model_v1.0.0"
shutil.copytree(path1, external_path)
```

### 6.4 自动化示例

```python
import threading
import time
from tiandao.L5_0_core.backup import get_backup_manager

def auto_backup_task():
    backup_manager = get_backup_manager()
    while True:
        backup_manager.create_unified_backup(
            model_name="auto_backup",
            description="自动每日备份",
            version=f"auto_{int(time.time())}",
        )
        time.sleep(86400)

backup_thread = threading.Thread(target=auto_backup_task, daemon=True)
backup_thread.start()
```

---

## 七、常见问题

### Q1：备份文件能否直接用 `tar` / `zip` 解压？

可以。统一备份系统使用标准压缩格式生成 `.tar.gz` 文件，必要时可手动解压；但建议优先使用系统内置的 `restore_unified_backup()`，因为它会自动处理分片合并与完整性验证。

### Q2：分片文件可以单独使用吗？

不可以。分片文件必须配合 `.chunk_index` 索引文件、按顺序合并后才能还原成原始文件。系统恢复流程会自动完成合并，无需手动操作。

### Q3：备份只覆盖权重而不覆盖代码可以吗？

不推荐。统一备份系统通过 `combined_hash` 绑定权重与代码版本；如果只覆盖其中一项，版本一致性保证会失效，可能导致权重与代码不兼容。

### Q4：备份目录默认在哪里？

默认在项目根目录的 `backups/`。可通过 `BACKUP_ROOT` 环境变量、`config.yaml` 中的 `backup_dir`，或 `UnifiedBackupManager.set_backup_root()` 自定义。

### Q5：备份会占用很多磁盘空间吗？

支持增量备份与压缩包；后续优化方向还包括差异备份。建议结合定期清理过期备份和外部存储多位置策略。

### Q6：是否支持云备份与加密？

当前版本不直接内置云备份与加密能力；后续优化方向包括云存储（OSS / S3）集成、敏感数据加密存储与安全传输。

---

## 八、变更记录

| 日期 | 版本 | 变更内容 | 维护者 |
|------|------|---------|--------|
| 2026-05-15 | 0.1.0 | 完成统一备份系统初版（权重 + 模型代码同时备份、组合哈希、命令行工具） | 天道系统架构组 |
| 2026-05-20 | 0.2.0 | 新增跨盘备份与大文件自动分片能力、分片索引文件、跨盘恢复流程 | 天道系统架构组 |
| 2026-05-26 | 1.0.0 | 合并 README、使用指南、跨盘备份指南为统一文档；统一路径为 `data/weights/` 与 `backups/`；统一 Python 模块路径为 `tiandao.L5_0_core.backup` | 天道系统架构组 |
