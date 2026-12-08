# 配置与数据文件夹治理专项方案

> **文档版本**：v1.0.0
> **发布日期**：2026-07-17
> **文档状态**：专项方案 · 待评审
> **维护者**：天道系统架构组
> **优先级**：P2

---

## 目录

1. [现状诊断](#1-现状诊断)
2. [治理目标与原则](#2-治理目标与原则)
3. [配置文件夹规范](#3-配置文件夹规范)
4. [数据文件夹规范](#4-数据文件夹规范)
5. [治理实施路线图](#5-治理实施路线图)
6. [工具与自动化](#6-工具与自动化)
7. [长效机制](#7-长效机制)

---

## 1. 现状诊断

### 1.1 配置文件夹现状

`configs/` 目录当前状态：

```
configs/
├── _generated/           # 自动生成的配置（13个JSON）
├── _legacy/              # 遗留配置（大量历史遗留文件）
│   ├── dead_orphan_20260706/
│   ├── indexed_unconsumed_20260706/
│   ├── migration_old/
│   ├── modules_old/      # 45+ 个旧模块配置
│   ├── orphan_configs_20260713/
│   └── orphan_wiring_20260713/
├── environment/          # 环境配置
├── hud/                  # HUD 国际化
├── layers/               # 层级配置（6层 × 多个yaml）
│   ├── layer1_adapters/  (8个文件)
│   ├── layer2_definitions/
│   ├── layer3_toolkit/   (3个文件)
│   ├── layer4_foundation/ (45+个文件)
│   ├── layer5_engines/   (7个文件)
│   └── layer6_runtime/
├── lifecycle/            # 生命周期配置
├── model/                # 模型配置
├── modules/              # 模块配置
├── omni/                 # 全能配置
├── pipelines/            # 管道配置
├── policy/               # 策略配置
├── process_flows/        # 流程配置（4个JSON，版本混乱）
├── recovery/             # 恢复配置
├── resources/            # 资源配置
├── sensory/              # 感官配置
├── signal/               # 信号配置
├── system_migration/     # 系统迁移配置
├── systems/              # C4子系统配置（11个子系统）
├── tiandao_os/           # 操作系统配置
├── training/             # 训练配置
├── wiring/               # 接线配置（40+个文件）
├── .pylintrc             # 代码检查配置
├── alias_registry.yaml
├── api_registry.yaml
├── attention.yaml
├── auto_scan.yaml
├── cognitive_matrix_assembly.yaml
├── consciousness_ensemble.yaml
├── continuous_learning.json
├── dependency_registry.yaml
├── device_manager.yaml
├── dimension.yaml
├── dynamic_imports.yaml
├── environment.yml
├── feature_registry.yaml
├── foundation_baseclasses.yaml
├── hardware_registry.yaml
├── ... (约 50+ 个顶层零散配置文件)
```

### 1.2 配置文件夹主要问题

| 问题 | 具体表现 | 严重程度 |
|------|---------|---------|
| **顶层文件过多** | 50+ 个零散 yaml/json 文件平铺在顶层 | 🔴 高 |
| **分类体系混乱** | 同时存在 layers/、systems/、wiring/、resources/ 多种分类维度 | 🔴 高 |
| **历史遗留堆积** | _legacy/ 目录下有 6 个子目录，100+ 个遗留文件 | 🟡 中 |
| **版本管理缺失** | process_flows/ 下同时存在 v1.0.0、v1.0.1、v1.1.0 多个版本 | 🟡 中 |
| **命名不统一** | 有的用 snake_case，有的用 kebab-case，有的中英文混用 | 🟡 中 |
| **生成文件混入** | _generated/ 目录与人工维护的配置混在一起 | 🟢 低 |

### 1.3 数据文件夹现状

`data/` 目录当前状态：

```
data/
├── annotations/          # 标注数据
├── archive/              # 归档
├── artifacts/            # 制品
├── auto_master/          # 自动化主报告
├── automation/           # 自动化系统
├── autonomous_explore/   # 自主探索数据
├── autonomous_output/    # 自主输出
├── autonomy_test/        # 自治测试数据（20+个JSON）
├── backup/               # 备份
├── benchmarks/           # 性能基准
├── consciousness_snapshots/  # 意识快照
├── continuity/           # 连续性数据
├── custom_datasets/      # 自定义数据集
├── deployments/          # 部署数据
├── dreaming/             # 梦境数据
├── environment/          # 环境数据
├── environment_sketches/ # 环境草图
├── evolution_reports/    # 进化报告
├── exam_reports/         # 考试报告（20+个JSON）
├── exports/              # 导出数据
├── feature_slices/       # 特征切片
├── golden_baselines/     # 黄金基线（3个版本）
├── heartbeat/            # 心跳数据
├── init_reports/         # 初始化报告
├── knowledge/            # 知识数据
├── knowledge_integration/ # 知识整合
├── learn/                # 学习数据
├── manus_reports/        # Manus报告
├── memory/               # 记忆数据
├── modelscope_datasets/  # ModelScope数据集
├── movie_watch/          # 看电影数据
├── multimodal_learn/     # 多模态学习
├── paper_cache/          # 论文缓存
├── params/               # 参数数据
├── process_flows/        # 流程数据
├── reports/              # 报告数据
├── resources/            # 资源数据
├── sad/                  # 悲伤音频（250个wav）
├── self_evolving/        # 自进化数据
├── sessions/             # 会话数据
├── snapshots/            # 快照数据
├── states/               # 状态数据（大量压缩状态文件）
├── storage/              # 存储
├── surprise/             # 惊喜音频（250个wav）
├── test_reports/         # 测试报告
├── test_results/         # 测试结果
├── text/                 # 文本数据
├── tianshu/              # 天枢数据
├── training/             # 训练数据
├── validation/           # 验证数据
├── vision/               # 视觉数据
├── vocab/                # 词汇表
├── web_cache/            # Web缓存
├── web_learning/         # Web学习
├── webwright_outputs/    # WebWright输出（30+个子目录）
├── weight_snapshots/     # 权重快照
├── integrity_manifest.json
├── keys.db
├── memory_distillation_tracker.json
├── users.db
```

### 1.4 数据文件夹主要问题

| 问题 | 具体表现 | 严重程度 |
|------|---------|---------|
| **目录层级过平** | 50+ 个一级子目录，缺少分类层级 | 🔴 高 |
| **临时/测试数据多** | autonomy_test/、exam_reports/、test_results/ 等测试数据大量堆积 | 🔴 高 |
| **缺少生命周期管理** | 数据无过期清理机制，只增不减 | 🟡 中 |
| **数据库文件散落** | keys.db、users.db 等多个 db 文件散落在各处 | 🟡 中 |
| **音频资源占空间** | sad/ + surprise/ 共 500 个 wav 文件，可能有冗余 | 🟡 中 |
| **分类维度不统一** | 有的按功能分（knowledge/）、有的按来源分（web_cache/）、有的按模态分（vision/） | 🟡 中 |

---

## 2. 治理目标与原则

### 2.1 治理目标

1. **配置文件夹**：建立清晰的分类体系，顶层文件控制在 10 个以内
2. **数据文件夹**：建立 5-7 个一级分类目录，覆盖所有数据类型
3. **生命周期管理**：建立数据过期、归档、清理机制
4. **可追溯性**：所有配置和数据的变更可追踪
5. **自动化**：提供工具脚本支持日常治理操作

### 2.2 治理原则

| 原则 | 说明 |
|------|------|
| **向后兼容** | 不破坏现有引用，通过软链接或重定向逐步迁移 |
| **渐进式推进** | 分阶段治理，不搞一次性大爆炸 |
| **配置代码化** | 关键配置纳入版本控制，生成配置与人工配置分离 |
| **数据分层存储** | 热数据 / 温数据 / 冷数据 / 归档数据 分层管理 |
| **最小权限** | 配置和数据的访问权限最小化 |

---

## 3. 配置文件夹规范

### 3.1 目标目录结构

```
configs/
├── _generated/               # [保留] 自动生成的配置（机器维护）
├── _archive/                 # [新增] 归档的旧配置（按日期）
│   └── 20260717_legacy_cleanup/
├── environments/             # 环境配置（4种环境）
│   ├── base.yaml
│   ├── development.yaml
│   ├── staging.yaml
│   └── production.yaml
├── systems/                  # C4子系统配置（按系统分）
│   ├── systems_overview.yaml
│   ├── tiandao/
│   ├── tianshu/
│   ├── tianbing/
│   └── ... (其他子系统)
├── brain/                    # 全脑模型配置（核心）
│   ├── cognitive_matrix_assembly.yaml   # 主装配配置
│   ├── layers/               # 层级配置
│   │   ├── layer1_adapters/
│   │   ├── layer2_definitions/
│   │   ├── layer3_toolkit/
│   │   ├── layer4_foundation/
│   │   ├── layer5_engines/
│   │   └── layer6_runtime/
│   ├── wiring/               # 接线配置
│   │   ├── wiring_index.yaml
│   │   ├── wiring_rules.yaml
│   │   ├── cognitive_matrix/
│   │   ├── knowledge_graph/
│   │   └── world_model/
│   └── components/           # 组件配置
│       ├── attention.yaml
│       ├── memory.yaml
│       └── ...
├── modules/                  # 通用模块配置
│   ├── registry/             # 各种注册表
│   │   ├── module_registry.yaml
│   │   ├── model_registry.yaml
│   │   ├── api_registry.yaml
│   │   ├── feature_registry.yaml
│   │   └── ...
│   ├── training/             # 训练相关
│   │   ├── unified_training.yaml
│   │   ├── train_topology.yaml
│   │   └── ...
│   └── policies/             # 策略配置
│       ├── rate_limit.yaml
│       ├── fallback.yaml
│       └── circuit_breaker.yaml
├── resources/                # 资源配置
│   ├── model.yaml
│   ├── sensor.yaml
│   ├── vision.yaml
│   └── world_model/
├── ui/                       # UI 相关配置
│   ├── hud/
│   ├── hud_components.yaml
│   ├── mobile_components.yaml
│   └── desktop_components.yaml
├── i18n/                     # [新增] 国际化配置
│   └── zh-Hans.json
├── tools/                    # [新增] 工具配置
│   ├── .pylintrc
│   ├── mypy.ini
│   └── preprocessing_vocab.yaml
└── MANIFEST.yaml             # [新增] 配置清单索引
```

### 3.2 分类维度说明

采用**"主分类 + 子分类"**两级结构，主分类维度：

| 主分类目录 | 分类维度 | 包含内容 |
|-----------|---------|---------|
| `environments/` | 环境维度 | 不同部署环境的差异配置 |
| `systems/` | 系统维度 | C4 各子系统的独立配置 |
| `brain/` | 模型维度 | 全脑认知模型的所有配置（核心） |
| `modules/` | 功能维度 | 通用功能模块的配置 |
| `resources/` | 资源维度 | 模型、传感器、视觉等资源配置 |
| `ui/` | 界面维度 | HUD、前端组件等 UI 配置 |
| `i18n/` | 语言维度 | 国际化资源 |
| `tools/` | 工具维度 | 代码检查、预处理等工具配置 |

### 3.3 配置文件命名规范

```
{功能描述}_{类型}.{扩展名}
```

- **功能描述**：snake_case，清晰表达配置用途
- **类型**：config / registry / rules / mapping / schema
- **扩展名**：yaml 优先，复杂结构用 json

**示例：**
- ✅ `module_registry.yaml`
- ✅ `training_pipeline_config.yaml`
- ❌ `config.yaml`（太模糊）
- ❌ `my-config.json`（命名风格不统一）

### 3.4 历史遗留处理策略

| 类别 | 处理方式 | 目录 |
|------|---------|------|
| 确认无用的死配置 | 移动到 `_archive/`，按日期归档 | `_archive/YYYYMMDD_*/` |
| 尚未确认的孤儿配置 | 暂时保留在 `_legacy/`，标记待审核 | `_legacy/` |
| 迁移中的配置 | 保留旧路径，增加软链接到新路径 | 双轨并行 |
| 生成的配置 | 保留在 `_generated/`，加 .gitignore | `_generated/` |

---

## 4. 数据文件夹规范

### 4.1 目标目录结构

```
data/
├── _archive/                 # [新增] 归档数据（按日期归档）
│   └── 20260717_cleanup/
├── _temp/                    # [新增] 临时数据（可随时清理）
│   ├── test_reports/
│   ├── exam_reports/
│   └── autonomy_test/
├── knowledge/                # 知识与记忆（核心数据，长期保存）
│   ├── vocabulary/           # 词汇表
│   ├── knowledge_graph/      # 知识图谱
│   ├── concept_index/        # 概念索引
│   └── memories/             # 记忆存储
├── models/                   # [重命名] 模型相关数据
│   ├── checkpoints/          # 模型检查点
│   ├── weight_snapshots/     # 权重快照
│   ├── golden_baselines/     # 黄金基线
│   └── params/               # 参数文件
├── training/                 # 训练相关数据
│   ├── datasets/             # 数据集
│   ├── benchmarks/           # 性能基准
│   ├── self_evolving/        # 自进化数据
│   └── logs/                 # 训练日志
├── sensory/                  # [新增] 感官与多模态数据
│   ├── vision/               # 视觉数据
│   ├── audio/                # 音频数据
│   │   ├── sad/              # 悲伤情感音频
│   │   └── surprise/         # 惊喜情感音频
│   ├── touch/                # 触觉数据
│   └── annotations/          # 标注数据
├── runtime/                  # [新增] 运行时状态
│   ├── states/               # 系统状态
│   ├── sessions/             # 会话数据
│   ├── snapshots/            # 快照
│   ├── consciousness/        # 意识快照
│   ├── continuity/           # 连续性数据
│   └── heartbeat/            # 心跳数据
├── experiments/              # [新增] 实验与测试数据
│   ├── exam_reports/         # 考试/评估报告
│   ├── autonomy_test/        # 自治测试
│   ├── webwright_outputs/    # WebWright实验输出
│   └── test_results/         # 测试结果
├── integrations/             # [新增] 外部系统数据
│   ├── web_cache/            # Web缓存
│   ├── web_learning/         # Web学习
│   ├── tianshu/              # 天枢数据
│   ├── modelscope_datasets/  # ModelScope数据集
│   └── paper_cache/          # 论文缓存
├── exports/                  # 导出数据（保留）
├── reports/                  # 报告数据（保留）
│   ├── auto_master/          # 自动化主报告
│   ├── manus_reports/        # Manus报告
│   └── evolution_reports/    # 进化报告
└── MANIFEST.yaml             # [新增] 数据目录清单索引
```

### 4.2 数据分类维度

| 主分类目录 | 数据性质 | 保留策略 | 备份策略 |
|-----------|---------|---------|---------|
| `knowledge/` | 核心知识数据 | 永久保留 | 全量备份 + 增量 |
| `models/` | 模型权重 | 按版本保留 | 全量备份 |
| `training/` | 训练数据 | 长期保留 | 按需备份 |
| `sensory/` | 感官数据 | 按容量轮转 | 按需备份 |
| `runtime/` | 运行时状态 | 30天轮转 | 不备份 |
| `experiments/` | 实验数据 | 90天归档 | 不备份 |
| `integrations/` | 外部数据 | 按TTL过期 | 不备份 |
| `_temp/` | 临时数据 | 7天清理 | 不备份 |
| `_archive/` | 归档数据 | 按需保留 | 冷存储 |

### 4.3 数据库文件规范

所有 SQLite/数据库文件统一放置：

```
data/
└── runtime/
    └── databases/
        ├── users.db
        ├── keys.db
        ├── tianshu_graph.db
        └── ...
```

根目录下的零散 db 文件通过软链接或配置路径迁移到统一位置。

### 4.4 大文件/资源文件策略

| 类型 | 当前位置 | 目标位置 | 处理方式 |
|------|---------|---------|---------|
| 音频文件 (wav) | `data/sad/`, `data/surprise/` | `data/sensory/audio/` | 迁移 + 建立索引 |
| 图像文件 | `data/environment_sketches/` | `data/sensory/vision/` | 迁移 |
| 压缩状态文件 | `data/states/*.gz` | `data/runtime/states/` | 迁移 + 30天轮转 |

---

## 5. 治理实施路线图

### 阶段 1：盘点与标记（1天）

| 任务 | 说明 | 产出 |
|------|------|------|
| 配置文件全量扫描 | 统计所有配置文件的引用关系 | 配置依赖图谱 |
| 数据文件全量扫描 | 统计数据文件类型、大小、访问频率 | 数据资产清单 |
| 风险评估 | 识别高风险迁移项 | 风险评估报告 |

### 阶段 2：配置治理（2-3天）

| 任务 | 说明 | 产出 |
|------|------|------|
| 建立目录骨架 | 创建新的目录结构 | 新目录结构 |
| 顶层配置分类 | 50+ 个顶层配置按分类归位 | 迁移后的配置文件 |
| 遗留配置归档 | 确认无用的配置移入 `_archive/` | 归档清单 |
| 配置索引文件 | 生成 `MANIFEST.yaml` | 配置索引 |
| 兼容处理 | 旧路径软链接 + 配置重定向 | 兼容性保障 |

### 阶段 3：数据治理（3-4天）

| 任务 | 说明 | 产出 |
|------|------|------|
| 建立目录骨架 | 创建新的数据分类目录 | 新目录结构 |
| 数据迁移 | 按分类迁移现有数据 | 迁移后的数据 |
| 数据库文件归位 | 零散 db 文件统一管理 | 统一的数据库目录 |
| 临时数据清理 | 清理可删除的测试/临时数据 | 清理报告 |
| 数据索引文件 | 生成数据资产清单 | 数据 MANIFEST |

### 阶段 4：工具与机制（2天）

| 任务 | 说明 | 产出 |
|------|------|------|
| 数据清理脚本 | 自动清理过期临时数据 | `scripts/cleanup_data.py` |
| 配置检查脚本 | 检查配置规范性 | `scripts/lint_configs.py` |
| 归档脚本 | 按策略自动归档 | `scripts/archive_data.py` |
| 使用文档 | 配置和数据目录使用规范 | 规范文档 |

### 阶段 5：长效机制（持续）

| 任务 | 说明 |
|------|------|
| 定期巡检 | 每月检查配置和数据目录健康度 |
| 配置评审 | 新增配置必须符合规范 |
| 数据生命周期 | 按策略自动轮转和归档 |

---

## 6. 工具与自动化

### 6.1 配置治理工具

```python
# scripts/config_linter.py
"""配置规范检查工具"""

def lint_config_structure():
    """检查配置目录结构是否符合规范"""
    pass

def check_naming_convention():
    """检查配置文件命名规范"""
    pass

def find_orphan_configs():
    """查找无引用的孤儿配置"""
    pass

def generate_config_manifest():
    """生成配置清单索引"""
    pass
```

### 6.2 数据治理工具

```python
# scripts/data_lifecycle_manager.py
"""数据生命周期管理工具"""

def cleanup_temp_data(days: int = 7):
    """清理 N 天前的临时数据"""
    pass

def archive_experiments(days: int = 90):
    """归档 90 天前的实验数据"""
    pass

def rotate_runtime_states(days: int = 30):
    """轮转运行时状态文件"""
    pass

def generate_data_manifest():
    """生成数据资产清单"""
    pass
```

---

## 7. 长效机制

### 7.1 配置管理规范

1. **新增配置流程**：
   - 确定配置所属分类 → 放置正确目录 → 遵循命名规范 → 更新 MANIFEST

2. **配置变更流程**：
   - 修改配置 → 记录变更原因 → 验证引用正确性

3. **废弃配置流程**：
   - 确认无引用 → 移入 `_archive/` → 定期彻底删除

### 7.2 数据管理规范

1. **数据写入规范**：
   - 按数据类型写入对应目录 → 遵循命名规范 → 元数据完整

2. **数据生命周期**：
   - 临时数据 7 天自动清理
   - 实验数据 90 天自动归档
   - 运行时状态 30 天轮转
   - 核心数据永久保留

3. **存储告警**：
   - 磁盘使用率 > 80% 触发告警
   - 自动清理临时数据释放空间

### 7.3 定期审计

| 审计项 | 频率 | 负责人 |
|-------|------|-------|
| 配置目录健康度检查 | 每月 | 架构组 |
| 数据目录空间统计 | 每周 | 系统组 |
| 孤儿配置/数据扫描 | 每季度 | 架构组 |
| 归档数据清理审核 | 每半年 | 架构组 |

---

## 附录

### A. 现有相关文档

| 文档 | 路径 | 说明 |
|------|------|------|
| 目录设计文档 | `docs/design/DIRECTORY_DESIGN.md` | 现有目录设计 |
| 数据目录指南 | `docs/design/DATA_DIRECTORY_GUIDE.md` | 现有数据目录指南 |
| 配置系统文档 | `docs/design/CONFIG_SYSTEM.md` | 配置系统说明 |

### B. 相关脚本

| 脚本 | 路径 | 说明 |
|------|------|------|
| 项目净化脚本 | `scripts/purge_project.py` | 已有的项目清理脚本 |
| 空目录清理 | `scripts/clean_empty_dirs.py` | 空目录清理工具 |
| 存储清理 | `scripts/clean_storage.py` | 存储清理工具 |

---

**文档结束**
