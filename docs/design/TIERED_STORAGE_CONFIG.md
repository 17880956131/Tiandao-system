# 分级存储策略配置

**天道系统数据分级存储方案**

---

## 📋 存储层级定义

### L1: 本地高速存储 (LOCAL_FAST)

**位置**: `data/local_fast/`

**用途**: 
- 训练过程中的实时权重
- 高频更新的状态文件
- 临时计算结果

**特性**:
- 读写速度最快（SSD）
- 不同步到云盘
- 自动版本控制（保留最近10个）
- 定期清理旧版本

**典型文件**:
```
- model_weights_step_*.pkl
- training_state_*.json
- online_weights_*.npy
```

**保留策略**:
- 最近10个版本
- 超过7天自动删除

---

### L2: 本地备份存储 (LOCAL_BACKUP)

**位置**: `data/local_backup/`

**用途**:
- 重要检查点
- 模型最佳版本
- 阶段性成果

**特性**:
- 中等读写速度
- 不同步到云盘
- 手动提升为云盘版本
- 定期备份到外部存储

**典型文件**:
```
- best_model_epoch_*.pkl
- checkpoint_step_*.pkl
- knowledge_graph_backup_*.json
```

**保留策略**:
- 最好的5个版本
- 超过30天自动删除
- 手动上传到cloud_sync

---

### L3: 云盘同步存储 (CLOUD_SYNC)

**位置**: `data/cloud_sync/`

**用途**:
- 最终模型版本
- 关键数据备份
- 多设备共享

**特性**:
- 通过WPS云盘同步
- 手动复制到这里
- 跨设备访问

**典型文件**:
```
- final_model_v1.0.pkl
- knowledge_snapshot_20260529.pkl
- project_backup_*.pkl
```

**保留策略**:
- 仅关键版本
- 手动管理
- 保留最近3个

---

### L4: 代码与配置 (CODE_CONFIG)

**位置**: `src/`, `configs/`, `docs/`

**用途**:
- 源代码
- 配置文件
- 文档

**特性**:
- 实时同步到云盘
- 使用Git版本控制
- 多设备共享

**典型文件**:
```
- src/**/*.py
- configs/**/*.yaml
- configs/**/*.json
- docs/**/*.md
```

**保留策略**:
- 由Git管理
- 云盘自动备份

---

## 🎯 数据类型映射

### 训练数据流

```
训练循环
  │
  ├─→ 实时权重 ──→ L1: local_fast (自动)
  │                   │
  │                   └─→ 定期提升到 L2
  │
  ├─→ 最佳权重 ──→ L2: local_backup (自动提升)
  │                   │
  │                   └─→ 手动提升到 L3: cloud_sync
  │
  └─→ 最终模型 ──→ L3: cloud_sync (手动)
```

### 知识管理

```
知识图谱构建
  │
  ├─→ 实时更新 ──→ L1: local_fast (自动)
  │
  ├─→ 阶段性快照 ──→ L2: local_backup (手动)
  │
  └─→ 重要版本 ──→ L3: cloud_sync (手动)
```

---

## ⚙️ 配置示例

### 训练脚本配置

```python
from tiandao.utils.async_storage import (
    AsyncStorageManager,
    StorageTier,
)

# 初始化存储管理器
storage = AsyncStorageManager(
    max_versions=10,      # L1保留10个版本
    save_interval=10.0,   # 每10秒批量保存
)

# 训练循环
for step in range(100000):
    # 训练...
    
    # L1: 高频权重（自动）
    if step % 100 == 0:
        storage.save_async(
            weights,
            "weights",
            tier=StorageTier.LOCAL_FAST,
            priority=5
        )
    
    # L2: 最佳权重（自动提升）
    if loss < best_loss:
        best_loss = loss
        storage.save_sync(
            best_weights,
            "best_weights",
            tier=StorageTier.LOCAL_BACKUP,
            metadata={"step": step, "loss": loss}
        )
    
    # L3: 关键版本（手动）
    if step % 10000 == 0:
        storage.promote_to_cloud("best_weights")
```

### 知识图谱配置

```python
# 知识图谱存储策略
knowledge_storage = {
    "realtime": {
        "tier": StorageTier.LOCAL_FAST,
        "auto_backup": True,
        "max_age_days": 7,
    },
    "snapshot": {
        "tier": StorageTier.LOCAL_BACKUP,
        "auto_backup": False,
        "keep_count": 5,
    },
    "archive": {
        "tier": StorageTier.CLOUD,
        "auto_backup": False,
        "manual_only": True,
    },
}
```

---

## 📊 存储空间估算

### 小型项目

| 层级 | 目录 | 典型大小 | 增长速率 |
|------|------|---------|---------|
| L1 | local_fast | 50-200 MB | 快 |
| L2 | local_backup | 100-500 MB | 中 |
| L3 | cloud_sync | 50-200 MB | 慢 |
| L4 | 代码+配置 | 10-50 MB | 极慢 |

### 总计

```
小型项目: ~200 MB - 1 GB
中型项目: ~1-5 GB
大型项目: ~5-20 GB
```

---

## 🔄 数据流转规则

### 自动流转

```
L1 → L2: 每小时检查，提升最佳权重
L1 → 清理: 超过7天或超过10个版本
L2 → 清理: 超过30天或超过5个版本
```

### 手动流转

```
L2 → L3: 重要版本手动提升
L3 → 外部: 定期备份到外部硬盘
```

### 清理规则

```
临时文件: 立即删除
L1 旧版本: 超过7天删除
L2 旧版本: 超过30天删除
L3 手动: 保留最近3个
```

---

## 🛡️ 数据保护策略

### 防丢失

1. **L1-L2 自动备份**
   - 本地双备份
   - 自动版本控制

2. **L3 云盘同步**
   - 防电脑损坏
   - 多设备访问

3. **外部备份**
   - 定期备份到外部硬盘
   - 离线存储

### 防损坏

1. **完整性检查**
   ```bash
   python scripts/data_integrity_tool.py check
   ```

2. **版本回退**
   ```bash
   python scripts/data_integrity_tool.py restore --name backup_name
   ```

3. **Git版本控制**
   ```bash
   git checkout -- <file>
   ```

---

## 🚀 性能优化

### 读写优化

1. **L1 本地高速**
   - 使用SSD
   - 内存映射文件
   - 批量写入

2. **L2 本地备份**
   - 增量备份
   - 压缩存储

3. **L3 云盘**
   - 仅上传关键版本
   - 手动触发

### 网络优化

1. **避免频繁上传**
   - 本地优先
   - 批量同步

2. **分离大小文件**
   - 大文件本地
   - 小文件云盘

---

## 📝 最佳实践

### ✅ 推荐做法

1. **权重保存频率**
   - 高频: 每100步 (L1)
   - 检查点: 每1000步 (L1→L2)
   - 关键: 手动提升 (L2→L3)

2. **知识图谱**
   - 实时更新: L1
   - 每日快照: L2
   - 每周归档: L3

3. **清理维护**
   - 每周运行: `python scripts/clean_storage.py`
   - 每月检查: 完整性验证
   - 每季度: 外部备份

### ❌ 避免做法

1. **不要每步都上传云盘**
   - 拖慢训练
   - 占用带宽

2. **不要保留所有版本**
   - 占用空间
   - 管理混乱

3. **不要忽略完整性检查**
   - 可能丢失数据
   - 损坏难以发现

---

## 🛠️ 管理工具

### 存储清理

```bash
# 查看存储使用
python scripts/clean_storage.py --usage

# 保守清理
python scripts/clean_storage.py --mode safe

# 激进清理
python scripts/clean_storage.py --mode aggressive
```

### 完整性检查

```bash
# 生成清单
python scripts/data_integrity_tool.py manifest

# 检查完整性
python scripts/data_integrity_tool.py check

# 备份
python scripts/data_integrity_tool.py backup --name backup_name

# 恢复
python scripts/data_integrity_tool.py restore --name backup_name
```

---

## 📞 故障处理

### 问题: L1空间不足

**解决**:
```bash
# 清理L1旧版本
python scripts/clean_storage.py --mode safe
```

### 问题: L2数据丢失

**解决**:
```bash
# 从L3恢复
python scripts/data_integrity_tool.py restore --name backup_name
```

### 问题: 云盘同步冲突

**解决**:
```bash
# 使用Git版本控制
git pull --rebase
# 或手动合并冲突
```

---

**文档版本**: 1.0.0
**最后更新**: 2026-05-29
