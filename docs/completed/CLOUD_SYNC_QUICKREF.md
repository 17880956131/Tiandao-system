
# 🚀 云盘同步快速参考

**天道系统 - 桌面同步模式最佳实践**

---

## ⚡ 常用命令

### 数据完整性
```bash
# 生成清单（首次）
python scripts/data_integrity_tool.py manifest

# 检查完整性
python scripts/data_integrity_tool.py check

# 备份数据
python scripts/data_integrity_tool.py backup --name my_backup

# 恢复数据
python scripts/data_integrity_tool.py restore --name backup_name
```

### 存储清理
```bash
# 查看存储使用
python scripts/clean_storage.py --usage

# 保守清理
python scripts/clean_storage.py --mode safe

# 激进清理
python scripts/clean_storage.py --mode aggressive
```

### 运行示例
```bash
python examples/storage_integration_example.py
```

---

## 💾 分级存储策略

| 层级 | 目录 | 同步 | 用途 | 保留 |
|------|------|------|------|------|
| **L1** | `data/local_fast/` | ❌ 不同步 | 实时权重 | 10个 |
| **L2** | `data/local_backup/` | ❌ 不同步 | 检查点 | 5个 |
| **L3** | `data/cloud_sync/` | ✅ 云盘同步 | 最终模型 | 3个 |
| **L4** | `src/` `configs/` | ✅ 云盘同步 | 代码配置 | Git |

---

## 🖥️ 基础代码

### 添加到训练脚本
```python
from tiandao.utils.async_storage import get_storage_manager, StorageTier

# 初始化
storage = get_storage_manager()
storage.start()

# 训练中保存（L1）
storage.save_async(model_weights, "weights", StorageTier.LOCAL_FAST)

# 重要checkpoint（L2）
storage.save_sync(best_weights, "best", StorageTier.LOCAL_BACKUP)

# 训练结束（L3）
storage.promote_to_cloud("best")

# 停止
storage.stop()
```

### 权重保存频率
```python
for step in range(100000):
    # 每100步 - L1高速存储
    if step % 100 == 0:
        storage.save_async(weights, "weights", StorageTier.LOCAL_FAST)
    
    # 最佳权重 - L2备份
    if loss < best_loss:
        storage.save_sync(best_weights, "best", StorageTier.LOCAL_BACKUP)
    
    # 每10000步 - L3云盘
    if step % 10000 == 0:
        storage.promote_to_cloud("best")
```

---

## 🎯 WPS云盘设置

### 需要排除的文件

在WPS云盘客户端中**排除**以下内容：

```
# 数据文件
*.npy *.npz *.pkl *.pth *.pt *.safetensors

# 大型数据目录
data/local_fast/
data/local_backup/
data/checkpoints/
data/models/
data/weights/
data/datasets/
data/cache/
data/logs/

# 临时文件
*.tmp *.temp *.log
__pycache__/
```

### 需要同步的内容

```
✅ src/          # 源代码
✅ configs/      # 配置
✅ docs/         # 文档
✅ scripts/      # 工具
✅ tests/        # 测试
✅ examples/     # 示例
✅ *.md          # 文档
```

---

## 📊 存储使用查看

```bash
# 查看各目录大小
python scripts/clean_storage.py --usage

# 输出示例:
# data/checkpoints/       10.68 MB
# data/local_fast/         0.39 MB
# data/weights/           27.01 MB
# 总计:                   ~40 MB
```

---

## 🧹 定期维护

### 每日
```bash
# 备份关键数据
python scripts/data_integrity_tool.py backup
```

### 每周
```bash
# 检查完整性
python scripts/data_integrity_tool.py check

# 清理旧文件
python scripts/clean_storage.py --mode safe
```

### 每月
```bash
# 激进清理
python scripts/clean_storage.py --mode aggressive

# 外部备份
# 手动复制 data/cloud_sync/ 到外部硬盘
```

---

## ⚠️ 故障排除

### 问题: 文件损坏
```bash
# 恢复备份
python scripts/data_integrity_tool.py restore --name last_good_backup
```

### 问题: C盘空间不足
```bash
# 1. 查看存储使用
python scripts/clean_storage.py --usage

# 2. 清理旧文件
python scripts/clean_storage.py --mode safe

# 3. 或修改WPS缓存路径到D盘
```

### 问题: 云盘同步冲突
```bash
# 使用Git
git pull --rebase
# 或手动合并
```

### 问题: 误删代码
```bash
# 恢复单个文件
git checkout -- <file>

# 回退到上一个提交
git reset --hard HEAD~1
```

---

## 📁 文档位置

| 文档 | 路径 | 说明 |
|------|------|------|
| 完整指南 | `docs/CLOUD_STORAGE_GUIDE.md` | 详细使用说明 |
| WPS配置 | `configs/WPS_CLOUD_SYNC_CONFIG.md` | WPS云盘设置 |
| 分级存储 | `configs/TIERED_STORAGE_CONFIG.md` | 存储策略详解 |
| 实施报告 | `docs/completed/CLOUD_SYNC_REPORT.md` | 实施总结 |

---

## 💡 核心原则

### ✅ 应该做的

1. **代码和配置实时同步**
   - 小文件，无问题
   - 享受云盘备份

2. **权重文件本地保存**
   - 不同步到云盘
   - 定期手动备份

3. **定期维护**
   - 每周检查完整性
   - 每月清理旧文件

### ❌ 避免做的

1. **不要同步大权重文件**
   - 拖慢云盘
   - 占用空间

2. **不要依赖云盘作为唯一备份**
   - Git + 云盘双重保护

3. **不要忽略维护**
   - 定期检查
   - 及时清理

---

## 🔄 完整工作流

```
┌─────────────────────────────────────────┐
│  1. 编写代码（本地，WPS后台同步）        │
├─────────────────────────────────────────┤
│  2. 提交Git（版本控制）                 │
├─────────────────────────────────────────┤
│  3. 训练模型                            │
│     ├─ L1: 高频权重 → local_fast/      │
│     └─ L2: 关键版本 → local_backup/     │
├─────────────────────────────────────────┤
│  4. 定期备份                            │
│     python data_integrity_tool.py backup │
├─────────────────────────────────────────┤
│  5. 上传关键版本                        │
│     L3: cloud_sync/（仅关键版本）         │
└─────────────────────────────────────────┘
```

---

**快速参考版本**: 2.0.0
**最后更新**: 2026-05-29
