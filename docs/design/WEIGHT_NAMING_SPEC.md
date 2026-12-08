# 天道系统 — 权重命名规范

> **文档版本**：v1.0.0
> **创建日期**：2026-07-17
> **适用范围**：L2 工具层 / L4 引擎层 / L5 服务层 — 所有权重文件的命名、存储与版本管理
> **参考实现**：`src/common/L2_0_tools/modeling/weights/whole_brain_checkpoint.py`
> **关联规范**：[CONFIG.md](CONFIG.md)、[ARCHITECTURE.md](ARCHITECTURE.md)、[DIRECTORY_DESIGN.md](DIRECTORY_DESIGN.md)

---

## 目录

1. [总体原则](#1-总体原则)
2. [文件命名规范](#2-文件命名规范)
3. [命名空间规范](#3-命名空间规范)
4. [版本号语义](#4-版本号语义)
5. [weight_meta.json 元数据格式](#5-weight_metajson-元数据格式)
6. [优化器状态文件](#6-优化器状态文件)
7. [历史版本管理](#7-历史版本管理)
8. [格式支持与优先级](#8-格式支持与优先级)
9. [分片与大型模型](#9-分片与大型模型)
10. [迁移与兼容](#10-迁移与兼容)
11. [用户级权重存储注册表](#11-用户级权重存储注册表)
12. [附录：文件名速查](#12-附录文件名速查)

---

## 1. 总体原则

### 1.1 设计目标

- **单一权重文件**：全脑状态（WB-CCM 全部22脑区129组件 + 历史扩展模块）合并为一个 `.wbc`（Whole-Brain Checkpoint）文件
- **自描述**：每个文件携带 `_meta.json` 元数据，包含 SHA256 校验和
- **向前兼容**：新格式自动识别旧格式并降级加载
- **最小化保留**：最多保留 5 个历史检查点，自动清理旧文件
- **格式优先**：safetensors > torch.save，safetensors 不可用时自动降级

### 1.2 设计理念

天道系统的权重文件遵循"**全脑统一**"原则：一个检查点文件承载所有脑区（22个脑区、129个组件）的完整状态。这与项目的全脑认知意识架构一致——训练是整体训练，保存也是整体保存。

---

## 2. 文件命名规范

### 2.1 检查点文件（主权重）

```
{prefix}_v{version}_{step:06d}{suffix}
```

| 组成部分 | 值 | 说明 |
|---------|---|------|
| `prefix` | `whole_brain` | 固定前缀，定义于 `CHECKPOINT_PREFIX` |
| `version` | 整数（默认 `1`） | 权重格式版本号，随结构变更递增 |
| `step` | 6位零填充整数 | 训练步数，范围 `000000`–`999999` |
| `suffix` | `.wbc` | WholeBrainCheckpoint 格式后缀，定义于 `CHECKPOINT_SUFFIX` |

**示例**：

```
whole_brain_v1_000000.wbc    # 初始检查点
whole_brain_v1_001000.wbc    # 第 1000 步
whole_brain_v1_005000.wbc    # 第 5000 步
whole_brain_v2_010000.wbc    # 格式升级到 v2
```

### 2.2 元数据文件

```
{prefix}_v{version}_{step:06d}_meta.json
```

与检查点文件同名，后缀为 `_meta.json`（`META_SUFFIX`）。

**示例**：`whole_brain_v1_001000_meta.json`

### 2.3 优化器文件

```
{prefix}_v{version}_{step:06d}_optim.pt
```

与检查点文件同名，后缀为 `_optim.pt`（`OPTIM_SUFFIX`）。

**示例**：`whole_brain_v1_001000_optim.pt`

### 2.4 用户级外部权重文件（safetensors）

用于从外部导入的预训练模型权重，命名规则：

```
{module_name}_v{version}.safetensors
```

| 组成部分 | 说明 |
|---------|------|
| `module_name` | 模块名，使用 snake_case 或 dot-separated |
| `version` | 语义版本号（`{major}.{minor}.{patch}`） |

**已有示例**：

```
self_assembling_model_v1.0.0.safetensors   # SelfAssemblingModel 1.0.0
self.assembling.model_v0.1.0.safetensors   # 旧格式 0.1.0（dot命名兼容）
small_model_v1.0.safetensors                # 小型测试模型
tiandao_main_lm_test.safetensors            # 主语言模型测试
```

### 2.5 目录结构

```
data/
├── checkpoints/                              ← 检查点（训练自动生成）
│   ├── whole_brain_v1_000000.wbc
│   ├── whole_brain_v1_000000_meta.json
│   ├── whole_brain_v1_000000_optim.pt
│   ├── whole_brain_v1_001000.wbc
│   ├── whole_brain_v1_001000_meta.json
│   ├── whole_brain_v1_001000_optim.pt
│   └── ...
│
└── weights/                                  ← 外部导入/用户级权重
    ├── self_assembling_model_v1.0.0.safetensors
    ├── self.assembling.model_v0.1.0.safetensors
    ├── small_model_v1.0.safetensors
    ├── migrated/                             ← 迁移中的旧权重
    │   ├── cognitive_matrix.safetensors
    │   ├── unified_model.safetensors
    │   └── ...
    ├── shards/                               ← 分片模型（>2GB）
    │   └── big_model/
    │       ├── chunk_0000.nshard
    │       ├── manifest.json
    │       └── version.txt
    ├── separated/                            ← 按模块分离的权重
    │   └── self_assembling_model/
    │       └── metadata.json
    ├── core/                                 ← 核心权重存档
    ├── current/                              ← 当前活跃权重
    └── per_module/                           ← 逐模块权重
```

---

## 3. 命名空间规范

### 3.1 语言模型组件参数（前缀 `model.`，脑区13组件）

> ⚠️ **命名澄清（2026-07-25）**：`model.` 前缀历史上称为"主模型参数"，实际只是
> **脑区13（language_system）语言组件 SelfAssemblingModel 的参数**。主模型 = WB-CCM，
> 其完整参数应分布在22脑区129组件下，统一前缀规划为 `whole_brain.*`（待统一）。
> 下方"主模型"措辞为 v3.1 历史命名，应理解为"语言模型组件"。

所有权重内部使用扁平化前缀命名，加载时按前缀拆分。

```
model.{layer_name}.{param_name}
```

| 示例键 | 含义 |
|--------|------|
| `model.embedding.weight` | 语言组件 embedding 层权重 |
| `model.transformer.layers.0.attn.q.weight` | 语言组件第0层注意力 Q 投影 |
| `model.lm_head.weight` | 语言组件语言头权重 |

**规则**：
- 前缀 `model.` 标记语言组件参数（历史称"主模型参数"，实际为脑区13组件）
- 加载时自动去掉 `model.` 前缀，恢复为原始 state_dict 键名

### 3.2 扩展模块参数

```
ext.{module_name}.{param_name}
```

| 示例键 | 含义 |
|--------|------|
| `ext.vision_encoder.conv1.weight` | 视觉编码器第一层卷积 |
| `ext.audio_encoder.encoder.layers.0.weight` | 音频编码器第0层 |
| `ext.amygdala_emotion_module.emotion_proj.weight` | 杏仁核情感投影 |
| `ext.cerebellum_cmac_controller.tile_weights` | 小脑 CMAC 平铺权重 |

**规则**：
- 前缀 `ext.` 标记扩展模块参数
- `module_name` 来自配置文件中组件的 `name` 字段（如 `vision_encoder`、`audio_encoder`）
- 加载时按 `ext.module_name` 分组成 `extensions_sd[module_name][param_name]`

### 3.3 不变量规则

- 所有键名使用 `.` 分隔符，不使用 `/` 或 `:`
- 禁止键名中包含 `__`（双下划线），该语法保留用于内部编码
- 键名区分大小写（与 PyTorch 原生行为一致）
- 扩展模块名必须与 `cognitive_matrix_assembly.yaml` 中组件的 `name` 严格一致

---

## 4. 版本号语义

### 4.1 语义版本号格式

```
{major}.{minor}.{patch}-{step}-{phase}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `major` | int | 重大架构变更（不向后兼容） |
| `minor` | int | 新增模块/脑区（向后兼容） |
| `patch` | int | 修复/调参（完全向后兼容） |
| `step` | int | 训练步数（可选，非检查点文件可用 `0`） |
| `phase` | string | 训练阶段（可选） |

### 4.2 版本递增规则

| 变更类型 | 版本变化 | 示例 |
|---------|---------|------|
| 新增脑区/扩展模块 | `minor++`, `patch=0` | `1.0.0` → `1.1.0` |
| 现有模块结构调整 | `major++`, `minor=patch=0` | `1.5.3` → `2.0.0` |
| 超参调整/Bug修复 | `patch++` | `1.0.0` → `1.0.1` |
| 格式版本升级（.wbc 内部结构） | `CHECKPOINT_PREFIX` 的 `_v{N}` 递增 | `v1` → `v2` |

### 4.3 训练阶段命名

| phase | 说明 |
|-------|------|
| `pretrain` | 预训练阶段 |
| `core_language` | 核心语言能力训练 |
| `multimodal` | 多模态融合训练 |
| `rl_finetune` | 强化学习微调 |
| `alignment` | 对齐/RLHF 阶段 |
| `unknown` | 未指定（默认值） |

### 4.4 真实示例

基于 `storage_metadata.json` 中的实际数据：

```json
{
  "self_assembling_model": {
    "version": "1.0.0",
    "step": 39,
    "loss": 5.808,
    "total_params": 1505053,
    "n_tensors": 74
  },
  "small_model": {
    "version": "1.0",
    "step": 10,
    "loss": 0.5,
    "total_params": 24768,
    "n_tensors": 4
  }
}
```

---

## 5. weight_meta.json 元数据格式

### 5.1 完整字段定义

每个 `.wbc` 文件伴随一个 `_meta.json` 文件。JSON Schema：

```json
{
  "version": 1,
  "step": 1000,
  "loss": 0.3542,
  "phase": "core_language",
  "timestamp": "2026-07-17T14:30:00",
  "sha256": "a1b2c3d4e5f6...",
  "model_keys": 156,
  "extension_modules": [
    "vision_encoder",
    "audio_encoder",
    "amygdala_emotion_module",
    "cerebellum_cmac_controller",
    "liquid_cognitive_bridge",
    "lif_neuron_array"
  ],
  "format": "safetensors",
  "optimizer_saved": true
}
```

### 5.2 字段说明

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `version` | int | 是 | 元数据格式版本（当前为 `1`） |
| `step` | int | 是 | 训练步数 |
| `loss` | float | 是 | 当前损失值 |
| `phase` | string | 是 | 训练阶段（见 §4.3） |
| `timestamp` | string | 是 | ISO 8601 格式时间戳（精确到秒） |
| `sha256` | string | 是 | `.wbc` 文件的 SHA256 哈希（64字符十六进制） |
| `model_keys` | int | 是 | 语言组件 state_dict 中参数数量（历史称"主模型"，实为脑区13组件） |
| `extension_modules` | string[] | 是 | 已保存的扩展模块名称列表 |
| `format` | string | 是 | 权重文件格式：`"safetensors"` 或 `"torch"` |
| `optimizer_saved` | bool | 是 | 是否保存了优化器/调度器状态 |

### 5.3 可选扩展字段

通过 `extra_meta` 参数可注入额外字段，仅接受 `(str, int, float, bool, list, dict, None)` 类型：

```json
{
  ...
  "lr": 0.0001,
  "batch_size": 32,
  "dataset": "tiandao_v4",
  "architecture_fingerprint": "efc6e2307f7f9b31",
  "schema_version": 3
}
```

### 5.4 加载时的 Hash 校验

从 `whole_brain_checkpoint.py` 中 `load()` 方法摘录的校验逻辑：

1. 读取 `_meta.json`，获取 `sha256` 期望值
2. 计算 `.wbc` 文件的实际 SHA256
3. 若不匹配：记录错误并拒绝加载，返回 `None`
4. 元数据中的 `format` 字段决定使用 `safetensors.torch.load_file` 还是 `torch.load` 加载

---

## 6. 优化器状态文件

### 6.1 文件格式

优化器状态使用 PyTorch 原生 `.pt` 格式存储（不是 safetensors），因为优化器状态包含 Python 特定对象（如动量缓冲区），safetensors 无法序列化。

```
whole_brain_v{version}_{step:06d}_optim.pt
```

### 6.2 内部结构

```python
{
    "optimizer": optimizer.state_dict(),   # 优化器状态字典
    "scheduler": scheduler.state_dict()    # 学习率调度器状态字典（可选）
}
```

### 6.3 加载行为

- 若 `_optim.pt` 文件不存在：仅加载权重，优化器从头初始化
- 若 `_optim.pt` 存在但格式异常：静默跳过（`except Exception: pass`），不阻塞训练恢复
- 元数据中 `optimizer_saved` 字段指示是否应存在优化器文件

---

## 7. 历史版本管理

### 7.1 保留策略

- **最大保留数**：`max_checkpoints = 5`（可配置）
- **清理策略**：按文件名排序，保留最新的 N 个，删除其余
- **清理触发**：每次 `save()` 成功后自动执行 `_cleanup()`
- **清理范围**：同时删除 `.wbc`、`_meta.json`、`_optim.pt` 三个文件

### 7.2 清理算法（来自 `_cleanup()`）

```python
entries = sorted(meta_files)              # 按文件名字母序（即按版本+步数）
if len(entries) <= max_checkpoints:
    return                                 # 无需清理
for entry in entries[:-max_checkpoints]:   # 删除最旧的
    os.remove(entry + ".wbc")
    os.remove(entry + "_meta.json")
    os.remove(entry + "_optim.pt")
```

### 7.3 手动管理命令

通过 `WholeBrainCheckpoint` 对象的方法：

| 方法 | 用途 |
|------|------|
| `list_checkpoints()` | 列出所有可用检查点的元数据列表 |
| `load(step=N)` | 加载指定步数的检查点 |
| `load_latest()` | 加载最新检查点 |
| `restore_model(...)` | 加载检查点并恢复到模型/扩展/优化器 |

---

## 8. 格式支持与优先级

### 8.1 格式优先级

```
safetensors  >  torch.save (zip)
```

### 8.2 保存决策

```python
if _SAFETENSORS_AVAILABLE:
    safetensors.torch.save_file(all_state, ckpt_path)  # 优先 safetensors
else:
    torch.save(all_state, ckpt_path, _use_new_zipfile_serialization=True)  # 降级
```

### 8.3 加载决策

```python
if _SAFETENSORS_AVAILABLE and meta.get("format") == "safetensors":
    all_state = safetensors.torch.load_file(ckpt_path)
else:
    all_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
```

### 8.4 safetensors 优势

- 安全性：无任意代码执行风险
- 零拷贝加载：内存映射，加载速度更快
- 跨框架：HuggingFace 生态通用格式
- 校验：内置哈希校验

### 8.5 torch.save 降级条件

1. `safetensors` 库未安装（`pip install safetensors` 缺失）
2. 加载旧格式检查点（元数据中 `format: "torch"`）
3. 优化器状态（总是用 `.pt`，因动量等 Python 对象不兼容 safetensors）

---

## 9. 分片与大型模型

### 9.1 分片触发条件

当模型总参数量超过 2GB 单文件限制时，启用分片存储：

```
data/weights/shards/{model_name}/
├── chunk_0000.nshard      ← 第 0 号分片（神经分片，`.nshard` = Neural Shard）
├── chunk_0001.nshard
├── chunk_0002.nshard
├── ...
├── manifest.json           ← 分片清单
└── version.txt             ← 分片格式版本
```

### 9.2 manifest.json 格式

```json
{
  "model_name": "big_model",
  "version": "1.0",
  "format": "sharded",
  "total_params": 657920,
  "num_shards": 1,
  "total_size_mb": 2.63,
  "shards": [
    {"chunk": "chunk_0000.nshard", "keys": 20, "size_mb": 2.63}
  ]
}
```

### 9.3 分片命名规则

```
chunk_{index:04d}.nshard
```

- `index`：从 0 开始的 4 位零填充序号
- `.nshard`：Neural Shard，天道系统独有的分片后缀

---

## 10. 迁移与兼容

### 10.1 旧格式兼容矩阵

| 旧格式 | 识别方式 | 加载行为 |
|--------|---------|---------|
| `*.safetensors`（无 meta） | 独立文件，单模块 | 直接 `safetensors.torch.load_file()` |
| `*.pt`（torch.save） | PyTorch 检查点 | `torch.load(map_location="cpu", weights_only=True)` |
| `*.pth`（旧命名） | 过时扩展名 | 识别为 torch 格式并重命名 |

### 10.2 迁移路径

```
旧格式 (*.safetensors/*.pt 分散在 data/weights/)
    │
    ├── data/weights/migrated/        ← 迁移暂存区（按模块归档）
    │   ├── cognitive_matrix.safetensors
    │   ├── embedding.safetensors
    │   ├── lm_head.safetensors
    │   └── migration_report.json
    │
    ▼
新格式 (whole_brain_vN_XXXXXX.wbc)
    │
    └── data/checkpoints/             ← 检查点主目录
```

### 10.3 向后加载保证

`WholeBrainCheckpoint.load()` 能够在旧到新路径之间读取：
- 自动检测文件名为旧格式时按旧方式加载
- `meta.format` 字段指示实际序列化格式
- `weights_only=True` 确保加载安全

---

## 11. 用户级权重存储注册表

### 11.1 storage_metadata.json

`data/weights/storage_metadata.json` 是用户级权重的全局注册表，记录所有外部导入的模型权重。

```json
{
  "version": "1.0.0",
  "created": 1782962766.4471428,
  "last_saved": 1784271400.4519355,
  "weights": {
    "model_name": {
      "version": "1.0.0",
      "path": "绝对路径",
      "format": "safetensors",
      "hash": "sha256...",
      "timestamp": 1782962766.4592173,
      "arch": "SelfAssemblingModel",
      "step": 39,
      "loss": 5.808,
      "total_params": 1505053,
      "n_tensors": 74
    }
  },
  "checkpoints": {
    "model_name": [
      {
        "step": 19,
        "loss": 6.818,
        "path": "data/checkpoints/.../step_00000019.pt",
        "timestamp": 1784192003.8364446
      }
    ]
  }
}
```

### 11.2 schema_meta.json（架构指纹）

`data/weights/schema_meta.json` 记录权重架构的全局元信息：

```json
{
  "schema_version": 3,
  "architecture_fingerprint": "efc6e2307f7f9b31",
  "config_version": "2.1",
  "source_version": "8.4.0",
  "branch_names": ["audio_encoder", "text_encoder", "touch_encoder", "vision_encoder"],
  "merge_dim": 256,
  "compressed": false,
  "has_torch": true
}
```

`architecture_fingerprint` 用于验证权重文件是否与当前架构兼容——若不匹配，说明模型结构已变更，需要迁移或重新训练。

---

## 12. 附录：文件名速查

### 12.1 检查点相关

| 文件 | 模式 | 示例 |
|------|------|------|
| 主权重 | `whole_brain_v{V}_{SSSSSS}.wbc` | `whole_brain_v1_001000.wbc` |
| 元数据 | `whole_brain_v{V}_{SSSSSS}_meta.json` | `whole_brain_v1_001000_meta.json` |
| 优化器 | `whole_brain_v{V}_{SSSSSS}_optim.pt` | `whole_brain_v1_001000_optim.pt` |

### 12.2 外部权重

| 文件 | 模式 | 示例 |
|------|------|------|
| 单文件权重 | `{module}_v{V.V.V}.safetensors` | `self_assembling_model_v1.0.0.safetensors` |
| 旧格式权重 | `{module}_v{V}.safetensors` | `small_model_v1.0.safetensors` |
| 测试权重 | `{module}.safetensors` | `tiandao_main_lm_test.safetensors` |

### 12.3 分片模型

| 文件 | 模式 | 示例 |
|------|------|------|
| 分片 | `chunk_{NNNN}.nshard` | `chunk_0000.nshard` |
| 清单 | `manifest.json` | `manifest.json` |
| 版本 | `version.txt` | `version.txt` |

### 12.4 迁移存档

| 文件 | 示例 |
|------|------|
| 迁移报告 | `data/weights/migrated/migration_report.json` |
| 已迁移权重 | `data/weights/migrated/cognitive_matrix.safetensors` |

### 12.5 全局注册表

| 文件 | 路径 |
|------|------|
| 存储注册表 | `data/weights/storage_metadata.json` |
| 架构指纹 | `data/weights/schema_meta.json` |

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0.0 | 2026-07-17 | 初始版本，覆盖文件命名、命名空间、版本语义、元数据、优化器状态、历史管理、格式支持、分片、迁移、注册表 |
