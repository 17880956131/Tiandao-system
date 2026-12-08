> **⚠️ DEPRECATED / 已归档文档**
>
> 本文档为历史记录，其内容可能已被更新版本的权威规范覆盖。
> 当前项目的权威架构规范请参阅：
> - docs/design/WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md — 全脑认知意识模型
> - docs/design/ARCHITECTURE.md — 天道系统统一架构
>
> 如需查阅历史方案细节，请参考当前版本的权威文档。

---
# 天道系统 — 目录结构设计规范

> **文档版本**：v1.0.0
> **更新日期**：2026-06-14
> **状态**：✅ 已批准
> **关联规范**：[DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md) [.trae/rules/project_rules.md](../.trae/rules/project_rules.md) [NEW_MODULE_COMPONENT_GUIDELINES.md](NEW_MODULE_COMPONENT_GUIDELINES.md)

---

> **一句话准则**：根目录只放 8 类目录 + 少量工程文件；源码深度 ≤4 层；数据统一归 `data/`；配置统一归 `configs/`。

---

## 一、现状问题

### 1.1 根目录冗余

| 目录 | 当前状态 | 问题 |
|------|----------|------|
| `storage/` | 8 个空子目录 | 与 `data/` 功能重复 |
| `tmp/` | 空 | 应为 `data/tmp/` |
| `models/` | 仅 1 个 JSON | 与 `data/models/` + `src/common/L4_1_models/` 混淆 |
| `images/` | 1000+ 测试图片 | 测试数据应在 `data/` 下 |
| `resources/` | 空 | 无用目录 |
| `services/` | 含代码引用文档 | 不是 src 也不是 docs，定位模糊 |
| `skills/` | 4 个 demo skill | demo 性质，可归 `examples/` |
| `tools/` | 不存在（已消失） | 曾有但不确定含义 |
| `client/` | TRAE IDE 完整代码 | **不属于 Tiandao 项目** |
| `third_party/` | 7 个外部仓库 | 应移到项目外或 `.gitignore` |

### 1.2 嵌套深度超标

| 路径 | 深度 | 问题 |
|------|:--:|------|
| `src/common/L4_1_models/cognitive/data/reflections/` | L5 | **数据文件出现在源码树中** |
| `src/common/L4_1_models/cognitive/logs/reflections/` | L5 | **日志出现在源码树中** |
| `src/common/L5_0_core/backup/architecture_evolution/` | L5 | 可压缩一级 |
| `src/systems/tiandao/stc/templates/definitions/` | L5 | 可压缩 |
| `src/data/extraction/extract_xxx/raw_weights/` | L5 | 应为 `data/extraction/` |

**结论**：所有 L5+ 路径都是数据/日志落在了源码树里，源码代码本身从未超过 L4。

---

## 二、设计原则

### 2.1 分离策略：按功能分离代码，按数据类别分离数据

| 域 | 组织原则 | 示例 |
|----|----------|------|
| **源码** `src/common/` | **功能分离** — L4_0_engines/L4_1_models/L5_0_core/L5_2_services 各司其职 | `L4_1_models/cognitive/`, `L5_0_core/train_system/` |
| **数据** `data/` | **按数据类别** — 权重/检查点/记忆/模型/参数 独立子目录 | `data/weights/`, `data/frequency_memories/` |
| **配置** `configs/` | **按配置域** — 编制器/注意力/路径/模块 独立文件 | `configs/orchestrator_registry.json` |
| **文档** `docs/` | **按主题** — 架构/训练/部署/设计 独立 md | `docs/ARCHITECTURE.md` |
| **测试** `tests/` | **按被测模块** — 与源码镜像结构 | `tests/models/`, `tests/core/` |

**为什么不用权限集中？**

如果把所有需要相同权限的文件放在一起（如把权重、检查点、模型权重、参数全放一个 `数据/` 目录下用一个权限），看似简化了权限管理，但代价是：
- 语义不清：`yolov8n.pt` 和 `latest.pt` 和 `freq_xxx.mem` 混在一起
- 备份/清理困难：训练 checkpoint 和视觉模型权重和记忆文件的清理策略完全不同
- 引用路径混乱：代码里 `data/unified_stuff/权重.pt?检查点.pt?记忆.mem?`

**所以按功能分离代码、按数据类别分离数据，路径本身就说明了文件用途。**

### 2.2 嵌套深度规则

| 路径起点 | 最大深度 | 含义 |
|----------|:--:|------|
| `src/common/` | **≤4 层** | `src/common/L4_1_models/cognitive/foo.py` ✅ |
| `data/` | **≤3 层** | `data/models/yolo/weights/` ✅ |
| `configs/` | **≤3 层** | `configs/pipelines/default_pipeline.yaml` ✅ |
| `docs/` | **≤3 层** | `docs/superpowers/specs/xxx.md` ✅ |
| `tests/` | **≤4 层** | 镜像 src/ 结构 |

**为什么是 4 层？**

Python 导入最自然的深度就是 3-4 层：
```python
from tiandao.L5_0_core.train_system import train_config          # L3 ✅
from tiandao.L4_1_models.transformer import tiandao_core_model     # L4 ✅
from tiandao.L4_1_models.cognitive.jepa_world_model import encoder # L5 ❌ 太深！
```

超过 4 层通常意味着：子包拆分过细、或数据/日志落在了源码树里。

### 2.3 `configs/` 为什么不叫 `data/configs/`

配置是**代码的一部分**——版本控制、代码审查、与源码路径一一对应。`configs/` 是项目的"元代码"，不是运行期产生的"数据"。所以独立在根目录是正确的。（[DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md) 有详细论证）

---

## 三、根目录权威定义

### 3.1 允许的 8 类根目录（强制执行）

| # | 目录 | 用途 | 规则 |
|:--:|------|------|------|
| 1 | `src/` | 所有 Python 源码 | 唯一源码根，`src/common/` 七层共享层 + `src/systems/` + `src/whole_brain/` |
| 2 | `configs/` | 所有配置文件 | 唯一配置根，含 JSON/YAML/子目录 |
| 3 | `data/` | **所有**运行时数据 | 权重、检查点、模型、记忆、快照、图片… |
| 4 | `tests/` | 所有测试代码 | 镜像 src/ 结构 |
| 5 | `scripts/` | 启动/验证/部署脚本 | 非库代码，可独立执行 |
| 6 | `docs/` | 所有项目文档 | 架构、设计、规范、报告 |
| 7 | `examples/` | 示例和 demo | 教学用途，非核心库代码 |
| 8 | `deployments/` | 部署相关配置 | Docker/Slurm/云部署 |

### 3.2 允许的根目录文件（≤15 个）

```
README.md           # 项目说明（必须）
LICENSE             # 许可证
pyproject.toml      # Python 项目元数据
setup.py            # 兼容旧 pip
requirements.txt    # pip 依赖
Dockerfile          # Docker 构建
docker-compose.yml  # Docker 编排
.gitignore          # Git 忽略规则
.pre-commit-config.yaml
pyrightconfig.json
```

### 3.3 当前违规项及纠正（✅ = 2026-06-14 已执行）

| 当前目录 | 问题 | 纠正 | 状态 |
|----------|------|------|:--:|
| `storage/` | 8 个空子目录，与 `data/` 重复 | → 删除（代码已引用 `data/storage/`） | ✅ |
| `tmp/` | 空 | → 删除（`data/tmp/` 已注册 path_registry） | ✅ |
| `models/` | 仅 `training_stats.json` | → `data/models/training_stats.json` | ✅ |
| `images/` | 1000+ 测试图片 | → `data/images/test/` + `data/images/dev/` | ✅ |
| `resources/` | 空 | → 删除 | ✅ |
| `skills/` | 4 个 demo skill | → `examples/skills/`（已注册 path_registry） | ✅ |
| `requirements/` | `base.txt` `venv_lock.txt` | ✅ 保留（pip 习惯约定） | — |
| `client/` | Android + Desktop + Mobile/Flutter + Terminal + Web | **多端同步和客户端，合法保留** | — |
| `third_party/` | 外部仓库克隆（已不存在） | 历史遗留已清理完毕 | — |
| `services/` | 含参考文档 + 重复代码 | → `docs/services/`（文档）、代码已在 `src/common/L5_2_services/` | ✅ |
| `backups/` | 14个子备份目录 | → `data/backups/`（path_registry 已有 data_backups_dir） | ✅ |
| `bin/` | 空 | → 删除 | ✅ |
| `_scan_dirs.py` | 审计临时脚本 | → 删除 | ✅ |
| `test_registry_mount.py` | 测试脚本 | → `scripts/test_registry_mount.py` | ✅ |
| `dataset_infos.json` | 数据集描述 | → `data/dataset_infos.json` | ✅ |

---

## 四、目标目录树（v2.0）

```
Tiandao-system/                        # 项目根
│
├── src/                               # [1] 所有源码
│   └── tiandao/
│       ├── core/                      # L3: 核心引擎（编制器/配置/路径/桥接/训练）
│       │   ├── path/                  # L4: 路径常量
│       │   ├── train_system/          # L4: 训练系统
│       │   └── backup/                # L4: 遗留备份
│       ├── L4_1_models/                    # L3: 模型层
│       │   ├── cognitive/            # L4: 认知模型（≤L4, 禁止 L5）
│       │   ├── transformer/          # L4: Transformer
│       │   ├── world_model/          # L4: 世界模型
│       │   │   └── components/       # L5 ❌ → 应合并到 L4
│       │   ├── snn/                  # L4: 脉冲神经网络
│       │   └── multimodal/           # L4: 多模态
│       ├── L5_2_services/                  # L3: 服务层
│       ├── utils/                     # L3: 工具
│       ├── hardware/                  # L3: 硬件抽象
│       ├── pipelines/                 # L3: 管道
│       └── visual/                    # L3: 视觉
│
├── configs/                           # [2] 所有配置 (≤L3)
│   ├── tiandao_system.json           # 全局主配置
│   ├── orchestrator_registry.json    # 编制器注册
│   ├── weight_registry.yaml          # 权重注册表
│   ├── training_core.json            # 训练参数
│   ├── attention_config.yaml         # 注意力
│   ├── system_config.yaml            # 系统运行时
│   ├── path_registry.yaml            # 路径权威
│   ├── modules/                       # 模块集成子文件 (43个)
│   ├── pipelines/                     # 管道配置
│   └── resources/                     # 资源/传感器/模型配置
│
├── data/                              # [3] 所有运行时数据 (≤L3)
│   ├── weights/                       # 模型权重
│   │   ├── current/                   # 当前训练产出
│   │   └── refined/                   # 精炼后权重
│   ├── checkpoints/                   # 训练检查点
│   ├── L4_1_models/                        # 外部模型文件
│   │   ├── yolo/weights/              # YOLO 视觉权重
│   │   └── vctrl/                     # PP-VCtrl 模型
│   ├── frequency_memories/            # 频率记忆 (.mem)
│   │   ├── compressed/
│   │   └── distilled/
│   ├── memory_archive/                # 记忆归档
│   ├── weight_snapshots/              # 权重快照
│   ├── params/                        # 参数文件
│   ├── exports/                       # 导出文件
│   ├── images/                        # 图片数据（原 images/）
│   │   ├── test/
│   │   └── dev/
│   ├── extraction/                    # 提取产出（原 src/data/extraction/）
│   └── storage/                       # 通用存储（原 storage/）
│
├── tests/                             # [4] 测试 (≤L4, 镜像 src/)
│   ├── core/
│   ├── L4_1_models/
│   ├── L5_1_system/
│   └── integration/
│
├── scripts/                           # [5] 运行脚本
│   ├── run_e2e_multimodal.py
│   ├── verify_integration.py
│   └── ...
│
├── docs/                              # [6] 文档 (≤L3)
│   ├── ARCHITECTURE.md
│   ├── TRAINING_SYSTEM.md
│   ├── CONFIG_DRIVEN_ARCHITECTURE.md
│   ├── DIRECTORY_DESIGN.md            ← 本文档
│   ├── DEPLOYMENT.md
│   └── superpowers/specs/
│
├── examples/                          # [7] 示例/demo
│   ├── demos/
│   ├── skills/                        ← 原 skills/
│   ├── template/
│   └── parameters/
│
├── deployments/                       # [8] 部署配置
│   ├── configs/
│   └── slurm/
│
├── logs/                              # 运行日志（唯一不归 data/ 的特例）
│
├── requirements/                      # pip 依赖文件
│   ├── base.txt
│   └── venv_lock.txt
│
├── README.md
├── LICENSE
├── pyproject.toml
├── setup.py
├── Dockerfile
└── docker-compose.yml
```

---

## 五、目录设计决策记录

### 5.1 为什么 `logs/` 是特例？

日志文件产生频率最高（每秒可能多次写入），且需要与数据文件分开备份/清理策略。`data/` 下的文件通常是长期保留的（权重、检查点、记忆），而日志定期轮转删除。放置在同一层级便于 `rm -rf logs/*` 而不遍历 `data/`。

### 5.2 为什么源码树里不能再有 `data/` 或 `logs/`？

`src/common/L4_1_models/cognitive/data/reflections/` 和 `src/common/L4_1_models/cognitive/logs/reflections/` 是源码树中的**运行时产物**——它们不应该和 `.py` 文件混在一起。这些路径的产生是因为模块在 `__init__` 时使用相对路径创建了目录。正确做法是：代码引用 `data/reflections/`，由 `path_constants` 解析。

### 5.3 为什么 `storage/` 要移到 `data/` 下？

8 个空子目录 (`audit/cache/data/isolate/params/resources/snapshots/weights`) 的语义与 `data/` 的子目录完全重叠。合并到 `data/storage/` 可消除根目录歧义。

### 5.4 为什么 `models/` 在根目录是错的？

`src/common/L4_1_models/` 已经是模型代码。`data/models/` 已经是外部模型文件。根目录再来一个 `models/`（仅含一个 JSON）纯属混淆。

---

## 六、嵌套深度的强制执行

### 6.1 检查方法

```python
# ✅ ≤4 层：好的导入
from tiandao.L5_0_core.train_system import train_config        # L3
from tiandao.L4_1_models.transformer import tiandao_core_model  # L4
from tiandao.L4_1_models.cognitive import vision_encoder        # L3

# ❌ ≥5 层：需要重构
from tiandao.L4_1_models.cognitive.jepa_world_model import encoder  # L5
from tiandao.L4_1_models.world_model.components import integrator   # L5
```

### 6.2 超标修正策略

| 当前路径 | 修正 |
|----------|------|
| `models/cognitive/jepa_world_model/encoder.py` | → `models/cognitive/jepa_encoder.py`（扁平化） |
| `models/world_model/components/integrator.py` | → `models/world_model/integrator.py`（升一层） |
| `core/backup/architecture_evolution/` | → `core/backup/architecture_evolution.py`（单文件） |
| `stc/templates/definitions/` | → `stc/template_definitions.py`（合并） |

---

## 七、新目录创建规则

### 7.1 根目录下创建新目录

**必须满足以下条件之一**，否则放在 `data/` 或 `configs/` 下：

1. 是 `src/` `configs/` `data/` `tests/` `scripts/` `docs/` `examples/` `deployments/` 之一
2. 是 Python 包标准约定（`requirements/`）
3. 是构建工具标准约定（`.github/`）

**禁止**在根目录创建：`xxx_memories/`、`xxx_archive/`、`xxx_snapshots/`、`.pt` 文件、`.npy` 文件等。

### 7.2 源码树下创建新目录

必须满足：**从 `src/common/` 起算 ≤4 层**。如果构思的路径 ≥5 层，必须扁平化或重新分类。

---

## 八、变更历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0.0 | 2026-06-14 | 初始版本 — 8类根目录、4层深度限制、20+违规项纠正方案 |
