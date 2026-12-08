# 云盘同步最佳实践指南

针对使用WPS云盘等云存储同步天道系统项目时遇到的问题，提供完整的解决方案。

## 📋 目录

1. [项目架构优势](#项目架构优势)
2. [云盘同步策略](#云盘同步策略)
3. [数据完整性工具](#数据完整性工具)
4. [常见问题处理](#常见问题处理)

---

## 🏗️ 项目架构优势

你的天道系统架构设计**天生适合云盘同步**！

### 三层分离设计

```
第一层：模型定义（源代码）
  └─ src/common/L4_1_models/
     └─ 纯Python代码，体积小，云盘完美同步

第二层：模型构建（运行时）
  └─ 代码实例化网络架构，无需预训练文件

第三层：检查点（可选）
  └─ data/checkpoints/ (Git已忽略)
  └─ 本地生成，不占用云盘空间
```

### Git忽略策略（已配置）

查看 `.gitignore` 文件，所有大文件都已被正确忽略：
- `*.pth`, `*.pt`, `*.safetensors` - 模型权重文件
- `data/checkpoints/`, `data/models/`, `data/weights/` - 数据目录
- `*.gz` - 压缩文件（部分）

---

## ☁️ 云盘同步策略

### ✅ 推荐的云盘同步设置

**只同步以下内容：**
- `src/` - 源代码
- `configs/` - 配置文件
- `docs/` - 文档
- `scripts/` - 工具脚本
- `tests/` - 测试代码
- `.gitignore`, `*.md` 等配置文件

**不同步或选择性同步：**
- `data/` - 运行时数据（可选，见下文）
- `logs/` - 日志文件（建议不同步）
- `__pycache__/`, `*.pyc` - Python缓存（已被Git忽略）
- `node_modules/` - Node依赖（已被Git忽略）

### data/ 目录的智能同步策略

data/ 目录可以分为几类处理：

| 目录 | 同步策略 | 说明 |
|------|---------|------|
| `data/states/` | 选择性 | 状态快照，使用工具定期备份 |
| `data/knowledge/` | 选择性 | 知识图谱，重要但可自举 |
| `data/params/` | 选择性 | 动态参数 |
| `data/datasets/` | 不同步 | 数据集，可以重新下载 |
| `data/checkpoints/` | 不同步 | Git已忽略 |
| `data/cache/` | 不同步 | 缓存，可重新生成 |

---

## 🛠️ 数据完整性工具

### 工具位置

`scripts/data_integrity_tool.py` - 数据完整性管理工具

### 快速开始

```bash
# 1. 生成初始完整性清单（首次使用）
python scripts/data_integrity_tool.py manifest

# 2. 定期检查数据完整性
python scripts/data_integrity_tool.py check

# 3. 云盘同步前先备份
python scripts/data_integrity_tool.py backup --name before_sync_20260529

# 4. 发现问题时列出可用备份
python scripts/data_integrity_tool.py list

# 5. 需要时从备份恢复
python scripts/data_integrity_tool.py restore --name backup_20260529_123456
```

### 工具功能详解

#### 1. 生成清单 (manifest)

扫描关键数据文件，记录哈希值和元数据：

```bash
python scripts/data_integrity_tool.py manifest
```

生成的文件：
- `data/integrity_manifest.json` - 当前清单
- `data/backups/integrity/manifest_<timestamp>.json` - 时间戳备份

#### 2. 检查完整性 (check)

验证文件是否被损坏或修改：

```bash
python scripts/data_integrity_tool.py check
```

输出示例：
```
🔍 验证数据完整性...
✅ 正常: states/system_state_1777005732.json.gz
❌ 损坏: knowledge/knowledge_graph.json
❌ 缺失: params/dynamic_params.json

📊 验证结果:
   正常文件: 15
   损坏文件: 1
   缺失文件: 1
```

#### 3. 智能备份 (backup)

只备份关键文件，节省空间：

```bash
python scripts/data_integrity_tool.py backup --name my_backup
```

备份位置：`data/backups/integrity/my_backup/`

#### 4. 列出备份 (list)

查看所有可用备份：

```bash
python scripts/data_integrity_tool.py list
```

#### 5. 恢复数据 (restore)

从指定备份恢复：

```bash
python scripts/data_integrity_tool.py restore --name backup_20260529_123456
```

### 推荐的工作流程

```
┌─────────────────────────────────────────┐
│  1. 完成工作，准备关闭电脑              │
├─────────────────────────────────────────┤
│  2. 运行: python data_integrity_tool.py backup  │
│  3. 运行: python data_integrity_tool.py manifest│
├─────────────────────────────────────────┤
│  4. 等待云盘同步完成                    │
├─────────────────────────────────────────┤
│  5. 下次使用前:                         │
│     python data_integrity_tool.py check │
├─────────────────────────────────────────┤
│  6. 如果有问题:                         │
│     python data_integrity_tool.py restore │
└─────────────────────────────────────────┘
```

---

## 🚨 常见问题处理

### 问题1：云盘同步时文件损坏

**症状**：JSON文件无法读取，数据库报错

**解决方案**：
```bash
# 1. 检查完整性
python scripts/data_integrity_tool.py check

# 2. 从最近的备份恢复
python scripts/data_integrity_tool.py list
python scripts/data_integrity_tool.py restore --name <backup_name>
```

### 问题2：数据被意外删除

**症状**：文件缺失

**解决方案**：
```bash
# 使用工具恢复
python scripts/data_integrity_tool.py restore --name <last_good_backup>
```

### 问题3：云盘空间不足

**解决方案**：
1. 不同步 `data/datasets/` - 数据集可以重新下载
2. 不同步 `data/cache/` - 缓存可以重新生成
3. 定期清理旧备份：只保留最近3-5个备份
4. 使用工具的智能备份功能，只备份关键文件

### 问题4：多设备同步冲突

**解决方案**：
1. 每个设备使用独立的 data/ 目录（通过配置）
2. 共享的知识通过导出/导入机制同步
3. 使用Git分支管理代码变更

---

## 🔄 自举与重新学习

### 完全从头开始

如果所有数据都丢失了，不要担心！系统可以从零开始：

```python
from tiandao.L4_1_models.cognitive import LightweightCognitiveSystem
from tiandao.L4_1_models.world_model import create_world_model

# 重新初始化系统
system = LightweightCognitiveSystem()
world_model = create_world_model("basic")

# 自监督学习重新积累知识
system.train_self_supervised(steps=1000)
```

### 部分恢复策略

1. 优先恢复知识图谱
2. 恢复关键参数
3. 其他数据让系统重新学习

---

## 📱 手机访问建议

WPS云盘的手机端很方便，但要注意：

**可以查看：**
- 文档（`.md` 文件）
- 配置文件（`.json`, `.yaml`）
- 小图片

**避免在手机端：**
- 编辑代码文件
- 修改数据文件
- 删除重要文件

---

## 🎯 最佳实践清单

- [ ] 首次使用：运行 `python scripts/data_integrity_tool.py manifest`
- [ ] 每次重要工作后：运行 `backup`
- [ ] 云盘同步后：运行 `check` 验证
- [ ] 定期清理旧备份（保留3-5个）
- [ ] 重要变更前：先备份
- [ ] 不要在云盘同步时关闭程序
- [ ] 不要在多设备同时运行系统

---

## 📞 需要帮助？

如果遇到问题：
1. 先检查完整性
2. 尝试从备份恢复
3. 查看日志文件
4. 系统可以自举，最坏情况从零开始学习

---

*记住：代码是核心，数据可以重新学习！* ✨

---

## 📎 附录：快速参考

### ⚡ 常用命令

```bash
# 生成清单（首次）
python scripts/data_integrity_tool.py manifest

# 检查完整性
python scripts/data_integrity_tool.py check

# 备份数据
python scripts/data_integrity_tool.py backup --name my_backup

# 恢复数据
python scripts/data_integrity_tool.py restore --name backup_name

# 查看存储使用
python scripts/clean_storage.py --usage

# 保守清理 / 激进清理
python scripts/clean_storage.py --mode safe
python scripts/clean_storage.py --mode aggressive
```

### 💾 分级存储策略

| 层级 | 目录 | 同步 | 用途 | 保留 |
|------|------|------|------|------|
| **L1** | `data/local_fast/` | 不同步 | 实时权重 | 10个 |
| **L2** | `data/local_backup/` | 不同步 | 检查点 | 5个 |
| **L3** | `data/cloud_sync/` | 云盘同步 | 最终模型 | 3个 |
| **L4** | `src/` `configs/` | 云盘同步 | 代码配置 | Git |

### 🎯 WPS云盘排除列表

```
*.npy *.npz *.pkl *.pth *.pt *.safetensors
data/local_fast/  data/local_backup/  data/checkpoints/
data/models/  data/weights/  data/datasets/
data/cache/  data/logs/  *.tmp *.temp  __pycache__/
```

### 🧹 定期维护

| 频率 | 操作 |
|------|------|
| 每日 | `python scripts/data_integrity_tool.py backup` |
| 每周 | `check` + `clean_storage.py --mode safe` |
| 每月 | `clean_storage.py --mode aggressive` + 外部硬盘备份 |
