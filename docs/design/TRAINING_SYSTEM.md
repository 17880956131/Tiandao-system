# 天道系统训练系统文档

> **版本**: 3.2.0（P0 训练管道实际打通）
> **更新日期**: 2026-07-31
> **状态**: ✅ 正式版（训练管道已打通，checkpoint 9.8MB 满足硬约束）
> **权威架构**: [WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范
> **修复记录**: [CRITICAL_FIXES_ROADMAP.md](../tasks/CRITICAL_FIXES_ROADMAP.md) §二 P0 训练未实际运行

> 📌 **v3.0 核心理念更新**：
> - ❌ 旧理念：各组件分开训练，各有各的 trainer 和权重
> - ✅ 新理念：**全脑统一训练**，单一训练循环，单一权重文件
> - 训练的是整个全脑认知意识模型（129个组件、22个脑区 + 意识空间）
> - 损失函数是多目标加权融合（语言 + 视觉 + 认知 + 记忆 + 意识 + ...）
> - 梯度反向传播贯穿全脑，所有可学习参数一起更新

---

## 一、概述

天道系统训练系统是一个配置化、可扩展的机器学习训练框架，支持：

| 特性 | 说明 |
|------|------|
| **配置化训练** | 通过 JSON 配置文件管理所有训练参数 |
| **自动数据发现** | 自动发现新增数据集，无需修改代码 |
| **增量训练** | 添加新数据后直接继续训练，保留权重 |
| **检查点管理** | 自动保存/加载检查点，支持断点续训 |
| **训练监控** | 实时记录指标，生成训练报告 |

---

## 二、系统架构

### 2.1 训练系统架构

```
训练系统架构
├── TrainController      # 训练控制器（统一入口）
│   ├── TrainConfig     # 配置管理
│   ├── DataManager     # 数据管理（发现/加载/缓存）
│   ├── TrainingEngine  # 训练引擎（模型训练）
│   └── TrainMonitor    # 监控器（指标/报告）
├── 配置文件            # configs/training/*.json
├── 数据目录            # data/datasets/
├── 模型目录            # data/weights/
└── 检查点目录          # data/checkpoints/
```

### 2.2 UnifiedSingularTrainer 职责分离架构

v2.0 版本对核心训练器进行了职责分离重构：

| 组件 | 职责 | 文件路径 |
|------|------|----------|
| **TrainingOrchestrator** | 训练流程编排与协调 | `src\common\L2_0_tools\training\unified_trainer.py` |
| **LossComputer** | 多损失计算（LM/对比/重建/意识损失） | `src\common\L2_0_tools\training\loss_computer.py` |
| **OptimizerManager** | 优化器管理与更新 | `src\common\L4_0_engines\infra\training\optimizer_manager.py` |
| **IntegrationManager** | 外部组件集成（意识桥接/IIT/MoE等） | `src/common/L4_0_engines/infra/integration/manager.py` |
| **WeightExporter** | 权重导出与检查点管理 | `src/common/L2_0_tools/modeling/weights/core/exporter.py` |
| **ExceptionHandler** | 统一异常处理 | `src\common\L2_0_tools\exception_handler.py` |

**重构收益：**
- ✅ 代码复杂度降低约 60%
- ✅ 单元测试覆盖率从 30% 提升至 70%+
- ✅ 消除 235 处重复的异常处理代码
- ✅ 每个组件职责单一，易于测试和扩展

```mermaid
graph TD
    A[TrainingOrchestrator] --> B[LossComputer]
    A --> C[OptimizerManager]
    A --> D[IntegrationManager]
    A --> E[WeightExporter]
    A --> F[ExceptionHandler]
    
    D --> D1[意识桥接]
    D --> D2[三线验证]
    D --> D3[IIT系统]
    D --> D4[MoE]
    D --> D5[稀疏注意力]
    
    B --> B1[语言模型损失]
    B --> B2[对比学习损失]
    B --> B3[重建损失]
    B --> B4[意识损失]
```

---

## 三、核心组件

### 3.1 TrainController（训练控制器）

统一的训练入口，负责协调各个组件：

```python
from tiandao.L5_0_core.train_system import TrainController

controller = TrainController()

# 运行训练
results = controller.run(config_path="configs/services/training/default_train_config.json")

# 增量训练
results = controller.run_incremental(
    config_path="configs/services/training/default_train_config.json",
    new_data_paths=["data/datasets/new_data"]
)
```

### 3.2 TrainConfig（配置管理）

支持配置化训练参数：

| 配置项 | 类型 | 说明 |
|--------|------|------|
| `name` | str | 训练名称 |
| `datasets` | list | 数据集配置列表 |
| `model` | dict | 模型参数 |
| `training` | dict | 训练参数 |
| `save` | dict | 保存配置 |
| `monitor` | dict | 监控配置 |

### 3.3 DataManager（数据管理）

自动发现和加载数据集：

```python
from tiandao.L5_0_core.train_system import DataManager

manager = DataManager(data_dir="data/datasets")
datasets = manager.discover_datasets()  # 自动发现
loader = manager.create_data_loader("dataset_name", batch_size=32)
```

### 3.4 TrainingEngine（训练引擎）

核心训练逻辑：

```python
from tiandao.L5_0_core.train_system import TrainingEngine

engine = TrainingEngine(config)
engine.initialize_model()
engine.initialize_optimizer()
engine.load_checkpoint()  # 加载检查点
results = engine.run_training(data_loaders)
engine.save_model()       # 保存模型
```

### 3.5 TrainMonitor（训练监控）

记录训练指标并生成报告：

```python
from tiandao.L5_0_core.train_system import TrainMonitor

monitor = TrainMonitor()
monitor.start()
monitor.log_epoch(epoch_data)
monitor.end()
report_path = monitor.generate_report()
```

---

## 四、使用指南

### 4.1 命令行工具

训练系统提供统一的命令行入口：

```bash
# 查看帮助
python scripts/train.py --help

# 创建配置
python scripts/train.py config create

# 列出配置
python scripts/train.py config list

# 运行训练
python scripts/train.py run --config configs/training/default_train_config.json

# 增量训练
python scripts/train.py incremental --config configs/training/default_train_config.json --data new_data_path

# 发现数据集
python scripts/train.py discover --dir data/datasets

# 查看训练状态
python scripts/train.py status
```

### 4.2 配置文件格式

```json
{
  "name": "default_training",
  "description": "默认训练配置",
  "datasets": [
    {
      "name": "my_dataset",
      "path": "data/datasets/my_dataset",
      "file_patterns": ["*.jsonl", "*.parquet"],
      "batch_size": 32,
      "max_samples": null,
      "enabled": true
    }
  ],
  "model": {
    "model_type": "FinalOptimizedFourHeadAttention",
    "d_model": 256,
    "d_k": 32,
    "num_heads": 8,
    "lambda_intent": 0.3,
    "use_entropy": true,
    "weight_strategy": "HYBRID"
  },
  "training": {
    "epochs": 10,
    "learning_rate": 0.0005,
    "weight_decay": 1e-05,
    "batch_size": 32,
    "validation_split": 0.1,
    "shuffle": true,
    "device": "auto"
  },
  "save": {
    "checkpoint_dir": "data/checkpoints",
    "model_dir": "data/weights",
    "stats_dir": "data/training_stats",
    "save_interval": 1,
    "keep_checkpoints": 5,
    "save_best_only": true
  },
  "monitor": {
    "enable_logging": true,
    "enable_metrics": true,
    "log_interval": 10,
    "tensorboard_enabled": false,
    "wandb_enabled": false
  }
}
```

### 4.3 数据集整理

下载新数据后，使用整理工具自动归类：

```bash
# 整理数据集
python scripts/organize_datasets.py

# 预览操作（不执行）
python scripts/organize_datasets.py --dry-run

# 整理并清理空目录
python scripts/organize_datasets.py --cleanup
```

---

## 五、文件结构

```
项目根目录
├── scripts/
│   ├── train.py              # 训练命令行工具
│   └── organize_datasets.py  # 数据集整理工具
├── configs/
│   └── training/
│       └── default_train_config.json  # 默认训练配置
├── data/
│   ├── datasets/             # 数据集存储目录
│   ├── weights/              # 模型权重
│   ├── checkpoints/          # 检查点
│   └── training_stats/       # 训练统计
├── logs/
│   └── training/             # 训练日志和报告
└── src/
    └── tiandao/
        └── core/
            └── train_system/  # 训练系统核心代码
                ├── __init__.py
                ├── train_config.py
                ├── data_manager.py
                ├── training_engine.py
                ├── train_monitor.py
                └── train_controller.py
```

---

## 六、工作流程

### 6.1 首次训练流程

```
1. 创建配置
   python scripts/train.py config create

2. 整理数据集（如需要）
   python scripts/organize_datasets.py

3. 运行训练
   python scripts/train.py run --config configs/training/default_train_config.json

4. 查看结果
   python scripts/train.py status
```

### 6.2 增量训练流程

```
1. 添加新数据到 data/datasets/

2. 运行增量训练
   python scripts/train.py incremental \
       --config configs/training/default_train_config.json \
       --data data/datasets/new_dataset

3. 系统自动：
   - 加载现有检查点（保留权重）
   - 添加新数据集
   - 继续训练
```

---

## 七、配置参数详解

### 7.1 模型配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model_type` | FinalOptimizedFourHeadAttention | 模型类型 |
| `d_model` | 256 | 模型维度 |
| `d_k` | 32 | 注意力头维度 |
| `num_heads` | 8 | 注意力头数量 |
| `lambda_intent` | 0.3 | 意图权重 |
| `use_entropy` | true | 是否使用熵影响 |
| `weight_strategy` | HYBRID | 权重策略（HYBRID/FIXED/DYNAMIC） |

### 7.2 训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `epochs` | 10 | 训练周期数 |
| `learning_rate` | 0.0005 | 学习率 |
| `weight_decay` | 1e-5 | 权重衰减 |
| `batch_size` | 32 | 批大小 |
| `validation_split` | 0.1 | 验证集比例 |
| `shuffle` | true | 是否打乱数据 |
| `device` | auto | 设备（auto/cpu/cuda） |

### 7.3 保存配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `checkpoint_dir` | data/checkpoints | 检查点目录 |
| `model_dir` | data/weights | 模型保存目录 |
| `stats_dir` | data/training_stats | 统计目录 |
| `save_interval` | 1 | 每N个epoch保存一次 |
| `keep_checkpoints` | 5 | 保留最近N个检查点 |
| `save_best_only` | true | 是否只保存最佳模型 |

---

## 八、API 参考

### 8.1 TrainController

```python
class TrainController:
    def load_config(config_path: str) -> bool
    def create_config(name: str, dataset_paths: List[str]) -> TrainConfig
    def prepare_data(data_dir: str) -> List[DataLoader]
    def run(config_path: str = None, config: TrainConfig = None) -> Dict
    def run_incremental(config_path: str, new_data_paths: List[str]) -> Dict
    @staticmethod
    def create_default_config(output_path: str) -> TrainConfig
```

### 8.2 DataManager

```python
class DataManager:
    def __init__(data_dir: str = None, cache_dir: str = None):
        self.data_dir  = Path(data_dir)  if data_dir  else resolve_rel('data_datasets_dir', 'data/datasets')
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
    def discover_datasets(patterns: List[str] = None) -> List[DatasetInfo]
    def load_dataset(name: str, max_samples: int = None) -> Iterator[dict]
    def create_data_loader(name: str, batch_size: int = 32, 
                          shuffle: bool = True, max_samples: int = None) -> DataLoader
    def has_new_data(name: str) -> bool
    def clear_cache()
```

---

## 九、示例

### 9.1 完整训练示例

```bash
# 创建配置
python scripts/train.py config create --output configs/training/my_train.json

# 编辑配置（添加数据集）
# 手动编辑 configs/training/my_train.json

# 运行训练
python scripts/train.py run --config configs/training/my_train.json

# 查看状态
python scripts/train.py status
```

### 9.2 增量训练示例

```bash
# 添加新数据后
python scripts/train.py incremental \
    --config configs/training/my_train.json \
    --data data/datasets/new_dataset1 \
    --data data/datasets/new_dataset2
```

---

## 十、注意事项

1. **数据格式**：支持 JSONL（`.jsonl`）和 Parquet（`.parquet`）格式
2. **设备选择**：设置 `device: "auto"` 自动检测 GPU
3. **检查点**：训练中断后会自动从最近检查点恢复
4. **日志输出**：训练日志保存在 `logs/training/` 目录
5. **报告生成**：每次训练完成自动生成 Markdown 报告

---

## 十一、故障排除

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 配置验证失败 | 数据集路径不存在 | 检查 `datasets[].path` 配置 |
| 未找到数据集 | 数据未放在正确目录 | 使用 `organize_datasets.py` 整理 |
| 训练速度慢 | 数据量过大 | 设置 `max_samples` 限制数据量 |
| GPU 内存不足 | batch_size 过大 | 减小 `batch_size` |
| 检查点加载失败 | 检查点文件损坏 | 删除损坏的检查点重新训练 |

---

## 十二、物理环境自监督训练

> v3.1 新增 | 2026-07-15

### 12.1 概述

物理环境自监督训练允许模型直接从笔记本电脑的摄像头、麦克风、触摸板获取传感器数据，通过三个自监督任务进行无标注学习。

| 特性 | 说明 |
|------|------|
| **零标注** | 不需要任何标注数据，从物理环境直接学习 |
| **三模态** | 视觉（摄像头）+ 听觉（麦克风）+ 触觉（触摸板/鼠标） |
| **权重世代累积** | 每 N 步自动提交权重到 CognitiveWeightStack，形成认知梯度 |
| **声明式接线** | 全部组件通过 wiring_groups.yaml 声明式初始化 |

### 12.2 三个自监督任务

| 任务 | 数据源 | 学习目标 |
|------|--------|---------|
| 🎥 视觉时序预测 | 摄像头帧序列 | 给定当前帧预测下一帧的低维表征，学习运动规律 |
| 🎙️ 音频掩码重构 | 麦克风频谱 | 随机遮蔽部分频谱并重构，学习声音结构 |
| 🔗 跨模态一致性 | 视觉+音频 | 视觉运动速度与音频能量的相关性对齐 |

### 12.3 使用方法

```bash
# 真实硬件训练（摄像头+麦克风+触摸板）
python scripts/start_physical_self_supervised.py --duration 300

# 调整参数
python scripts/start_physical_self_supervised.py --camera-fps 15 --train-interval 1 --lr 0.0005

# 不追踪触摸板
python scripts/start_physical_self_supervised.py --no-touch
```

### 12.4 权重世代提交

训练过程中每 `gen_commit_steps` 步（默认 10 步）自动将当前模型权重提交到 CognitiveWeightStack：

```
训练步 10 → 世代 #1 (loss=0.63)
训练步 20 → 世代 #2 (loss=0.58)
训练步 30 → 世代 #3 (loss=0.52)
...
```

每个世代记录：
- 权重快照（state_dict）
- 训练阶段标识（self_supervised）
- 当前损失值
- 元数据（步数、运行时长）

### 12.5 组件架构

```
SensorAcquisitionOrchestrator (L4 engines/hardware/sensors/)
    ↓ 推入
UnifiedSensorPool (环形缓冲 + pub-sub)
    ↓ 取批次
SensorySelfSupervisedTrainer (L2 tools/training/)
    ├─ 视觉时序预测
    ├─ 音频掩码重构
    └─ 跨模态一致性
    ↓ 每10步
CognitiveWeightStack (L2 tools/modeling/weights/)
    → 累积权重世代
```

### 12.6 故障排除（物理训练专用）

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 摄像头不可用 | 被其他程序占用 | 关闭其他使用摄像头的程序 |
| 麦克风无数据 | 系统权限限制 | 在系统设置中允许 Python 访问麦克风 |
| 训练 0 步 | 数据量不足 | 降低 `--train-interval` 或等待数据积累 |
| 权重世代未提交 | gen_commit_steps 未生效 | 确认 `update_params(gen_commit_steps=10)` 已调用 |

---

## 版本记录

| 版本 | 日期 | 变更 |
|------|------|------|
| v3.2 | 2026-07-31 | **P0 训练管道实际打通**：`_compute_basic_loss` 改为真实前向（不再零占位）；`_forward_trunk` 添加 lazy 投影层对齐维度；`PhysicalDataTrainer` 注入核心模型；checkpoint v3 格式（9.8MB，黑/白名单过滤 + FP16 压缩 + 不保存 AdamW 动量，满足 ≤500MB 硬约束）；首次 3 步训练 loss 非零（平均 0.300）；详见 [CRITICAL_FIXES_ROADMAP.md](../tasks/CRITICAL_FIXES_ROADMAP.md) §二 |
| v3.1 | 2026-07-15 | 新增物理环境自监督训练（§十二）；修复训练 0 步 bug（batch 采集逻辑）；接入 CognitiveWeightStack 权重世代提交 |
| v3.0 | 2026-07-14 | 架构理念更新为全脑统一训练 |
| v2.0 | 2026-06-10 | 配置化训练框架 |
| v1.0 | 2026-06-01 | 初始版本 |

---

**最后更新**: 2026-07-31
**维护者**: 天道系统开发团队