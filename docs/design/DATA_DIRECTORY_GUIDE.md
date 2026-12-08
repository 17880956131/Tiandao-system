# 天道系统 data 目录规范

> **文档版本**：v2.0.0
> **更新日期**：2026-07-01
> **关联配置**：[configs/path_registry.yaml](../configs/path_registry.yaml)
> **权威入口**：`common.L2_0_tools.path.canon.path_canon`

---

## 一、目录结构总览

```
data/
├── 📁 annotations/          # 标注数据
├── 📁 archive/              # 归档数据（只读）
├── 📁 audio/                # 音频数据
├── 📁 automation/           # 自动化系统数据 ⚠️
├── 📁 backups/              # 数据备份 ⚠️
├── 📁 cache/                # 缓存数据
├── 📁 checkpoints/          # 模型检查点 ⚠️
├── 📁 cognitive/            # 认知数据 ⚠️
├── 📁 custom_datasets/      # 自定义数据集
├── 📁 data_pool/            # 数据池 ⚠️
├── 📁 database/             # 数据库文件 ⚠️
├── 📁 datasets/             # 标准数据集 ⚠️
├── 📁 deployments/          # 部署数据 ⚠️
├── 📁 embeddings/           # 嵌入向量 ⚠️
├── 📁 environment/          # 环境感知数据
├── 📁 external/             # 外部服务数据
├── 📁 external_weights/     # 外部权重文件 ⚠️
├── 📁 images/               # 图像数据
├── 📁 kg_snapshots/         # 知识图谱快照 ⚠️
├── 📁 knowledge/            # 知识目录 ⚠️
├── 📁 knowledge_base/       # 知识库 ⚠️
├── 📁 knowledge_integration/# 知识整合 ⚠️
├── 📁 logs/                 # 数据日志
├── 📁 L4_1_models/               # 模型文件 ⚠️
├── 📁 modelscope_datasets/  # ModelScope数据集
├── 📁 modules/              # 模块数据
├── 📁 mujoco/               # MuJoCo仿真数据
├── 📁 network_cache/        # 网络缓存
├── 📁 params/               # 参数文件
├── 📁 process_flows/        # 流程数据 ⚠️
├── 📁 processed/            # 处理后数据
├── 📁 raw/                  # 原始数据
├── 📁 resources/            # 资源文件
├── 📁 results/              # 结果数据
├── 📁 simulation/           # 仿真数据
├── 📁 skynet/               # SkyNet数据 ⚠️
├── 📁 slices/               # 切片数据
├── 📁 states/               # 状态快照 ⚠️
├── 📁 storage/              # 存储目录
├── 📁 store/                # 数据存储 ⚠️
├── 📁 system_state/         # 系统状态 ⚠️
├── 📁 text/                 # 文本数据
├── 📁 training_data/        # 训练数据 ⚠️
├── 📁 validation/           # 验证数据
├── 📁 versions/             # 版本记录 ⚠️
├── 📁 video/                # 视频数据
├── 📁 vision/               # 视觉数据
├── 📁 visualizations/       # 可视化数据
└── 📁 weights/              # 权重文件 ⚠️
```

> **⚠️ 标记**：受保护目录，删除前需确认

---

## 二、目录用途详解

### 2.1 核心数据目录

| 目录 | 用途 | 保护级别 |
|------|------|---------|
| `annotations/` | 数据标注文件 | 普通 |
| `archive/` | 历史归档数据（只读） | ⚠️ 受保护 |
| `audio/` | 音频采集和处理数据 | 普通 |
| `automation/` | 自动化系统配置和历史 | ⚠️ 受保护 |
| `backups/` | 数据备份快照 | ⚠️ 受保护 |
| `cache/` | 临时缓存文件 | 可清理 |
| `checkpoints/` | 训练检查点文件 | ⚠️ 受保护 |
| `cognitive/` | 认知状态和模型数据 | ⚠️ 受保护 |
| `custom_datasets/` | 用户自定义数据集 | 普通 |

### 2.2 数据池和处理

| 目录 | 用途 | 保护级别 |
|------|------|---------|
| `data_pool/` | 实时数据采集池 | ⚠️ 受保护 |
| `database/` | SQLite等数据库文件 | ⚠️ 受保护 |
| `datasets/` | 标准数据集存储 | ⚠️ 受保护 |
| `deployments/` | 部署相关配置和规则 | ⚠️ 受保护 |
| `embeddings/` | 预训练和动态嵌入向量 | ⚠️ 受保护 |
| `environment/` | 环境感知学习数据 | 普通 |
| `external/` | 外部服务（如Ollama）数据 | 普通 |
| `external_weights/` | 外部模型权重文件 | ⚠️ 受保护 |

### 2.3 知识和模型

| 目录 | 用途 | 保护级别 |
|------|------|---------|
| `knowledge/` | 知识图谱和词汇数据 | ⚠️ 受保护 |
| `knowledge_base/` | 知识库存储 | ⚠️ 受保护 |
| `knowledge_integration/` | 知识整合中间数据 | ⚠️ 受保护 |
| `models/` | 模型文件和配置 | ⚠️ 受保护 |
| `modelscope_datasets/` | ModelScope数据集缓存 | 普通 |
| `modules/` | 模块相关数据 | 普通 |

### 2.4 状态和结果

| 目录 | 用途 | 保护级别 |
|------|------|---------|
| `states/` | 系统状态快照 | ⚠️ 受保护 |
| `system_state/` | 细粒度系统状态 | ⚠️ 受保护 |
| `results/` | 运行结果和分析数据 | 普通 |
| `training_data/` | 训练数据集 | ⚠️ 受保护 |
| `process_flows/` | 流程定义和版本 | ⚠️ 受保护 |

### 2.5 多媒体和可视化

| 目录 | 用途 | 保护级别 |
|------|------|---------|
| `images/` | 图像文件 | 普通 |
| `video/` | 视频数据 | 普通 |
| `vision/` | 视觉分析数据 | 普通 |
| `visualizations/` | 架构和模型可视化 | 普通 |
| `mujoco/` | MuJoCo仿真数据 | 普通 |
| `simulation/` | 仿真结果数据 | 普通 |

### 2.6 其他目录

| 目录 | 用途 | 保护级别 |
|------|------|---------|
| `logs/` | 数据处理日志 | 可清理 |
| `params/` | 动态参数配置 | 普通 |
| `processed/` | 处理后数据 | 普通 |
| `raw/` | 原始采集数据 | 普通 |
| `resources/` | 资源文件 | 普通 |
| `slices/` | 数据切片 | 普通 |
| `storage/` | 通用存储 | 普通 |
| `store/` | 结构化存储 | ⚠️ 受保护 |
| `versions/` | 版本历史记录 | ⚠️ 受保护 |
| `video/` | 视频数据 | 普通 |
| `weights/` | 模型权重文件 | ⚠️ 受保护 |

---

## 三、清理策略

### 3.1 可安全清理的目录

| 目录 | 清理策略 |
|------|---------|
| `cache/` | 随时可清理 |
| `logs/` | 保留最近7天 |
| `network_cache/` | 保留最近30天 |
| `slices/test/` | 测试完成后清理 |

### 3.2 需要谨慎处理的目录

| 目录 | 清理策略 |
|------|---------|
| `checkpoints/` | 保留最新N个检查点 |
| `states/` | 保留最近10个快照 |
| `results/` | 按项目组织，定期归档 |

---

## 四、路径访问方式

### 4.1 权威入口：path_canon（推荐 ✅）

**唯一正确的路径访问方式**，确保所有路径都相对于项目根目录：

```python
from common.L2_0_tools.path.canon import path_canon

# 获取 data 子目录
vocab_dir = path_canon.get_data_dir("vocab")          # → <project>/data/vocab
weights_dir = path_canon.get_weights_dir()             # → <project>/data/weights
checkpoints_dir = path_canon.get_checkpoints_dir()     # → <project>/data/checkpoints
logs_dir = path_canon.get_logs_dir()                   # → <project>/logs
configs_dir = path_canon.get_configs_dir()             # → <project>/configs

# 确保目录存在（懒创建）
path_canon.ensure("data/cache/temp")

# 解析任意路径
full_path = path_canon.resolve_path("data/custom/subdir")
```

### 4.2 模块级变量懒加载模式

当需要在模块顶层暴露路径常量时，**必须使用懒加载模式**，禁止导入时创建目录：

```python
from typing import Optional

_MY_DATA_DIR: Optional[str] = None

def _get_my_data_dir() -> str:
    global _MY_DATA_DIR
    if _MY_DATA_DIR is None:
        from common.L2_0_tools.path.canon import path_canon
        _MY_DATA_DIR = str(path_canon.get_data_dir("my_module"))
        import os
        os.makedirs(_MY_DATA_DIR, exist_ok=True)
    return _MY_DATA_DIR

def __getattr__(name: str):
    """保持 MY_DATA_DIR 变量名的向后兼容"""
    if name == "MY_DATA_DIR":
        return _get_my_data_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

### 4.3 函数默认参数注意事项

⚠️ **懒加载变量不能用作函数默认参数**，因为默认参数在函数定义时求值，此时 `__getattr__` 尚未触发，会导致 `NameError`。

**错误写法 ❌**：
```python
def my_function(data_dir: str = MY_DATA_DIR):
    ...
```

**正确写法 ✅**：
```python
def my_function(data_dir: Optional[str] = None):
    if data_dir is None:
        data_dir = MY_DATA_DIR  # 这里会触发 __getattr__
    ...
```

---

## 五、禁止事项

### 5.1 禁止导入副作用

❌ **禁止在模块顶层调用 `os.makedirs()` / `Path.mkdir()`**

这些调用会在导入模块时立即执行，导致：
- 目录创建在错误位置（路径计算错误时）
- 导入产生意外的副作用
- 难以排查目录来源

**检测工具**：
```bash
python scripts/detect_import_side_effects.py
```

### 5.2 禁止硬编码路径推导

❌ **禁止用 `os.path.dirname(__file__)` 向上推导项目根目录**

层数计算容易出错，且项目结构调整后路径全部失效。统一使用 `path_canon`。

**错误示例**：
```python
# ❌ 层数算错 → data 目录创建在 src/common/L2_0_tools/data/
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), "data")
```

### 5.3 禁止在 src/ 下创建 data 目录

❌ **任何 `data/` 目录都必须在项目根目录下**，`src/` 及其子目录下不应存在 `data/` 目录。

验证：
```bash
python scripts/detect_import_side_effects.py
# 同时手动检查 src/ 目录下是否有 data 子目录
```

---

## 六、目录注册验证

所有目录已在 `configs/common/path/path_registry.yaml` 中注册：

- **普通目录**：`permissions: ["read", "write"]`
- **受保护目录**：额外标记 `protected: true`
- **只读目录**：`permissions: ["read"]`

删除任何目录前，系统会检查注册表，受保护目录需要额外确认。
