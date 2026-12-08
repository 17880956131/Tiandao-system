# 天道系统文档统一设计标准

> **文档版本**：v2.1.0
> **生效日期**：2026-05-26
> **状态**：🔴 强制执行（docs/ 下所有文档与今后新建文档必须遵循）
> **关联规则**：[directory-naming.md](../.trae/rules/directory-naming.md)、[jgsj1.md](../.trae/rules/jgsj1.md)

---

## 一、规范目的

为防止不同 AI 会话/开发者各自创建命名、版本、术语、模块路径不一致的文档（如同一系统在不同文档中被称为"Tiandao 系统"、"认知意识矩阵系统"、"CRUA 架构系统"），本规范固化以下五项统一标准：

1. 系统命名标准
2. 文档元数据与版本号标准
3. 模块路径与目录引用标准
4. 文档模板与章节结构标准
5. 交叉引用与术语表标准

任何新写或重写的 docs/ 文档必须先核对本规范，否则不得提交。

---

## 二、系统命名标准

| 场景 | 唯一表达 | ❌ 禁止表达 |
|------|----------|-------------|
| 中文正式名 | **天道系统** | "Tiandao 系统"、"Tiandao-system 系统"、"认知意识矩阵系统" |
| 英文/代码名 | **Tiandao** | "TianDao"、"tian_dao"、"TIANDAO" |
| 项目仓库名 | **Tiandao-system** | "tiandao_system"、"tiandao-system" |
| Python 包名 | **tiandao** | "Tiandao"、"TIANDAO" |
| 主入口类 | **TiandaoSystem** | "天道系统类"、"Tiandao 系统类" |

**架构名称**：统一称为 **「七层金字塔沉积架构」**（不再使用 "CRUA"、"认知反射型统一架构"、"统一人工智能架构" 等别名）。

**子系统统一称谓**：

> ⚠️ **概念澄清**：此处"子系统"指天道系统**内部的功能模块/子系统**（C2/C3 级别），
> 不是独立系统（C4 级别）。真正的同级独立系统只有 3 个：天道、天网、天书。

| 功能域类型 | 唯一称谓 |
|-----------|---------|
| 模块依赖管理 | **模块依赖管理系统**（不叫"模块网络"、"模块包结构"，后两者为其子能力）|
| 模块网络组合 | **模块网络框架**（属于模块依赖管理系统的子能力） |
| 模块化包结构 | **模块包设计**（属于模块依赖管理系统的子能力） |
| 备份系统 | **统一备份系统** |
| 配置系统 | **统一配置系统** |
| 路径系统 | **统一路径系统** |
| 命名系统 | **命名规范系统** |

---

## 三、文档元数据与版本号标准

### 3.1 必备文档头部

每篇 docs/ 文档第一屏必须包含以下统一头部：

```markdown
# {文档标题}

> **文档版本**：v{X.Y.Z}
> **更新日期**：2026-MM-DD
> **文档状态**：草稿 / 已审核 / 已批准 / 已废弃
> **维护者**：天道系统架构组
> **关联规范**：[DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md)
```

### 3.2 版本号规则（语义化）

- `MAJOR.MINOR.PATCH`，与项目版本解耦，按文档自身演进编号
- **MAJOR**：文档结构重组、章节大幅删减
- **MINOR**：新增章节、补充新模块说明
- **PATCH**：文字修订、错别字、路径修正

### 3.3 变更记录段（文档末尾必备）

```markdown
## 变更记录

| 日期 | 版本 | 变更 | 作者 |
|------|------|------|------|
| 2026-05-26 | v1.0.0 | 初始版本 | 架构组 |
```

---

## 四、模块路径与目录引用标准

### 4.1 根目录命名（白名单）

完整白名单见 [directory-naming.md](../.trae/rules/directory-naming.md)。文档中引用根目录时**只能使用**：

| 唯一名称 | ❌ 禁止 |
|---------|---------|
| `configs/` | `config/`、`conf/`、`cfg/`、`settings/` |
| `data/` | `datas/`、`dataset/` |
| `docs/` | `doc/`、`documentation/` |
| `scripts/` | `script/`、`tools/` |
| `tests/` | `test/`、`testing/` |
| `src/` | `source/`、`sources/` |
| `logs/`（含 `logs/output/`） | `log/`、`output/` |
| `backups/` | `backup/` |
| `services/` | — |
| `requirements/` | `reqs/`、`deps/` |

### 4.2 权重/数据路径

| 唯一路径 | ❌ 禁止 |
|---------|---------|
| `data/weights/` | `resources/weights/`、`weights/` |
| `data/datasets/` | `datasets/`、`dataset/` |
| `data/knowledge/` | `knowledge/` |
| `configs/` | `resources/configs/` |

### 4.3 Python 模块路径

`src/common/L5_0_core/` 下当前 23 个子包（**文档中提到模块路径时必须使用以下名称**）：

```
src/common/L5_0_core/
├── agent/                  # 多智能体
├── api/                    # API 网关与处理器
├── backup/                 # 统一备份
├── cognitive/              # 认知系统
├── cognitive_core/         # 认知核心矩阵
├── command/                # 命令系统
├── communication/          # 异步通信
├── context/                # 上下文压缩
├── continuous_learning/    # 持续学习
├── data/                   # 数据加载/管理
├── data_management/        # 数据管理
├── distributed/            # 分布式
├── hardware/               # 硬件适配
├── knowledge_management/   # 知识管理
├── llm_core/               # LLM 核心
├── model_management/       # 模型管理
├── monitoring/             # 监控
├── multimodal/             # 多模态
├── path/                   # 路径系统
├── perception/             # 感知
├── skynet/                 # 天网系统
├── tools/                  # 工具注册与技能
└── weight_management/      # 权重管理
```

❌ 禁止在文档中出现以下已废弃路径：
- `tiandao.L5_0_core.optimization_pkg`
- `tiandao.L5_0_core.training`
- `tiandao.L5_0_core.memory`
- `tiandao.L5_0_core.security`（已并入 `api/security/`）
- `tiandao.L5_0_core.neural`（神经网络在 `src/common/L4_1_models/neural/`）
- `tiandao.L5_0_core.architecture`
- `tiandao.L5_0_core.model.management`（实际是 `tiandao.L5_0_core.model_management`）
- `tiandao.hardware`（实际是 `tiandao.L5_0_core.hardware`）

---

## 五、文档模板与章节结构标准

### 5.1 设计类文档模板（如 *_DESIGN.md）

```markdown
# {标题}
{元数据头部}

## 一、设计背景
## 二、设计目标
## 三、架构设计
### 3.1 整体架构
### 3.2 核心组件
## 四、详细设计
## 五、接口规范
## 六、与现有系统集成
## 七、变更记录
```

### 5.2 指南类文档模板（如 *_GUIDE.md）

```markdown
# {标题}
{元数据头部}

## 一、概述
## 二、快速开始
## 三、详细用法
## 四、配置说明
## 五、常见问题
## 六、变更记录
```

### 5.3 参考类文档模板（如 *_REFERENCE.md）

```markdown
# {标题}
{元数据头部}

## 一、概述
## 二、API 列表
## 三、数据结构
## 四、错误码
## 五、使用示例
## 六、变更记录
```

### 5.4 章节编号规则

- 一级章节用中文数字「一、二、三」或阿拉伯数字「1. 2. 3.」，**全文档统一其一**
- 二级及以下统一使用阿拉伯数字 `2.1`、`2.1.1`
- **严禁同一文档内出现 `2.1` 与 `2.15.1` 等跨段编号**（SYSTEM_DESIGN.md 旧版有此问题）

---

## 六、交叉引用与表情符号标准

### 6.1 交叉引用格式

**仅允许相对路径**（docs/ 内部）：

```markdown
✅ 正确
参见 [DIRECTORY_DESIGN.md](DIRECTORY_DESIGN.md)
参见 [.trae/rules/directory-naming.md](../.trae/rules/directory-naming.md)

❌ 禁止
参见 [配置目录设计](file:///c:/Users/17880/Desktop/Tiandao-system/docs/DIRECTORY_DESIGN.md)
```

绝对 `file:///` 路径应优先使用相对路径，但在设计文档（`docs/design/`）和任务文档（`docs/tasks/`）中允许使用绝对路径以确保代码引用的可点击性。AI 对话回复中无条件使用绝对路径。

### 6.2 表情符号约定

| 用途 | 唯一符号 |
|------|---------|
| 已完成 | ✅ |
| 未完成/禁止 | ❌ |
| 警告 | ⚠️ |
| 强制规范 | 🔴 |
| 新增（带版本） | `（新增于 v{X.Y.Z}）` ✅ 推荐文字方式 |

❌ 禁止滥用 "⭐ NEW"、"🔥 HOT"、emoji 装饰标题。新功能用文字标注 `（新增于 vX.Y.Z）` 即可。

---

## 七、术语统一表

| 概念 | 唯一术语 | ❌ 禁用别名 |
|------|----------|-------------|
| 主系统类 | TiandaoSystem | "天道实例"、"Tiandao 类" |
| 主架构 | 七层金字塔沉积架构 | "CRUA"、"统一架构"、"认知意识矩阵系统" |
| 模块 ID 系统 | 模块 ID 系统 | "MID 系统"（保留 MID 作为代码常量）|
| 配置目录 | configs/ | "配置文件夹"、"config 目录" |
| 权重目录 | data/weights/ | "权重存储"、"resources/weights/" |
| 备份目录 | backups/ | "备份存储"、"backup 目录" |
| 路径注册表 | configs/path_registry.yaml | "路径配置文件"、"path config" |
| 输出目录 | logs/output/ | "输出文件夹"、"output 目录" |
| 模块依赖 | configs/module_dependencies.json | "依赖配置文件" |

---

## 八、强制检查清单

每次新建/修改 docs/ 文档前，必须按以下顺序自检：

- [ ] 文档头部元数据完整（版本/日期/状态/维护者/关联规范）
- [ ] 系统名称遵循 §2（中文「天道系统」、英文 Tiandao）
- [ ] 所有路径遵循 §4（无 `config/`、`backup/`、`output/`、`resources/weights/`）
- [ ] 所有 Python 模块路径在 §4.3 白名单内
- [ ] 章节结构符合 §5 模板
- [ ] 章节编号无跨段错误
- [ ] 交叉引用使用相对路径
- [ ] `file:///` 链接目标存在（幽灵引用自检：`python scripts/check_ghost_doc_links.py` 必须 exit 0；已删除/迁移目标需显式登记 WHITELIST 并写明原因）
- [ ] 末尾包含变更记录段
- [ ] 不使用 ⭐ NEW 装饰

---

## 九、违规修复优先级

发现违规文档时按以下顺序修复：

1. **路径修正** → 全局替换违规路径表达
2. **术语修正** → 按 §7 术语统一表替换
3. **元数据补齐** → 补充头部与变更记录
4. **章节重构** → 按 §5 模板调整结构
5. **删除装饰** → 移除 ⭐ NEW 等无意义装饰

---

## 十、文件与目录命名规范

> 合并自 `NAMING_STANDARDS.md`（已废弃）。本规范适用于项目中所有 Python 源代码。

### 10.1 文件命名

- **全部小写字母**，使用下划线 `_` 分隔（snake_case）
- 禁止大写字母、连字符 `-`
- 测试文件格式：`test_{功能}.py`

| 文件类型 | 命名模式 | 示例 |
|---------|---------|------|
| 普通模块 | `{功能}.py` | `cognitive_engine.py` |
| 工具模块 | `{功能}_utils.py` | `data_utils.py` |
| 测试文件 | `test_{功能}.py` | `test_cognitive.py` |

❌ 禁止：`CamelCase.py`、`camelCase.py`、`kebab-case.py`、`ALL_CAPS.py`

### 10.2 类命名（PascalCase）

| 类类型 | 模式 | 示例 |
|-------|------|------|
| 普通类 | `{Noun}` | `CognitiveEngine` |
| 接口类 | `I{Noun}` | `IVisionPlugin` |
| 抽象类 | `Abstract{Noun}` | `AbstractProcessor` |
| 异常类 | `{Noun}Error` | `CognitiveError` |
| 数据类 | `{Noun}` | `DetectionResult` |

❌ 禁止：`snake_case_class`、`camelCaseClass`、`ALL_CAPS_CLASS`

### 10.3 函数/方法命名（snake_case）

| 类型 | 模式 | 示例 |
|------|------|------|
| 普通函数 | `{verb}_{noun}` | `process_data()` |
| 获取方法 | `get_{attribute}` | `get_config()` |
| 设置方法 | `set_{attribute}` | `set_config()` |
| 判断方法 | `is_{condition}` | `is_active()` |
| 私有方法 | `_{verb}_{noun}` | `_compute_weights()` |

### 10.4 变量与常量命名

| 类型 | 模式 | 示例 |
|------|------|------|
| 普通变量 | `snake_case` | `data_path` |
| 集合变量 | `{plural_noun}` | `detections`、`results` |
| 布尔变量 | `is_{condition}` 或 `has_{noun}` | `is_active`、`has_data` |
| 常量 | `ALL_CAPS` | `MAX_ITERATIONS` |

### 10.5 包命名与模块别名

- 包名：全小写，尽量简洁无下划线
- 别名保持一致性：

```python
# ✅ 正确
from tiandao.L5_0_core import cognitive
import numpy as np

# ❌ 错误
from Tiandao.Core import Cognitive
```

### 10.6 重复类名处理

当多个模块定义同名类时，按优先级处理：

| 场景 | 处理方式 |
|------|---------|
| 同一概念的不同实现 | 使用命名空间区分（如 `cognitive.State` vs `visual.State`） |
| 功能相似但不同 | 重命名以区分（如 `VisualCognitiveState`） |
| 完全重复 | 删除冗余实现，保留一个权威实现 |

### 10.7 代码审查命名清单

- [ ] 文件名是否符合 snake_case
- [ ] 类名是否符合 PascalCase
- [ ] 函数/方法名是否符合 snake_case
- [ ] 变量名是否符合 snake_case
- [ ] 是否有重复类名
- [ ] 模块别名是否一致
- [ ] 导入语句是否规范

---

## 十一、根目录统一设计与白名单

> 合并自已废弃的 `CONFIG_DIRECTORY_UNIFIED_DESIGN.md`。
> 完整规则见 [DIRECTORY_DESIGN.md](DIRECTORY_DESIGN.md)。

### 11.1 根目录命名白名单

项目根目录**只能使用**以下名称，禁止创建白名单外的目录：

| 唯一名称 | 用途 | ❌ 禁止别名 |
|---------|------|-------------|
| `configs/` | 所有配置文件 | `config/`、`conf/`、`cfg/`、`settings/` |
| `data/` | 运行时数据与数据集 | `datas/`、`dataset/` |
| `docs/` | 文档 | `doc/`、`documentation/` |
| `scripts/` | 工具脚本（含原 `tools/`） | `script/`、`tools/` |
| `tests/` | 测试代码 | `test/`、`testing/` |
| `src/` | 源代码 | `source/`、`sources/` |
| `logs/` | 运行日志与生成物（含 `logs/output/`） | `log/`、`output/` |
| `backups/` | 备份快照 | `backup/` |
| `services/` | 第三方服务集成 | — |
| `requirements/` | pip 依赖配置 | `reqs/`、`deps/` |
| `examples/` | 示例代码 | `example/`、`samples/`、`demo/` |
| `deployments/` | 部署相关 | `deploy/`、`deployment/` |
| `tmp/` | 临时文件 | `temp/`、`cache/` |
| `bin/` | 编译产物 | `build/`、`dist/` |

### 11.2 核心路径约定

| 路径 | 用途 | ❌ 禁止 |
|------|------|---------|
| `configs/` | 唯一配置目录 | `config/` |
| `data/weights/` | 模型权重 | `resources/weights/`、`weights/` |
| `data/datasets/` | 数据集 | `datasets/` |
| `backups/` | 备份 | `backup/` |
| `logs/output/` | 输出文件 | `output/` |

### 11.3 AI 开发前置检查清单

每次 AI 会话开始涉及配置/路径/目录任务前，必须执行：

1. **根目录核对**：列出根目录，对照白名单（§11.1）
2. **现存引用搜索**：`Grep "config/" *.py` 等检查已有拼写
3. **查阅权威来源**：`configs/common/path/path_registry.yaml` 中的 `config_root` 值

### 11.4 违规修复流程

1. **目录迁移** → 违规目录内容移入合规目录
2. **源码替换** → 全局替换所有硬编码引用
3. **元配置修正** → 更新 `project_config.json`、`path_registry.yaml`
4. **删除违规目录** → 确认空后删除
5. **删除一次性修复脚本** → 防止未来误执行

### 11.5 新增根目录审批流程

1. 先更新本规范与 `.trae/rules/directory-naming.md`
2. 更新 `configs/common/path/path_registry.yaml`
3. 最后才创建目录与代码——**禁止先建目录再补文档**

---

## 十二、项目目录结构指南

> 合并自 `PROJECT_STRUCTURE_GUIDE.md`（已废弃）。

### 12.1 顶层目录树

```
Tiandao-system/
├── configs/                 # 配置文件（唯一权威）
├── data/                    # 数据：datasets/、weights/、knowledge/ 等
├── logs/                    # 日志：output/ 输出、errors/ 错误
├── backups/                 # 备份快照
├── scripts/                 # 工具脚本
├── src/                     # 源代码（tiandao/ 主模块）
├── tests/                   # 测试
├── docs/                    # 文档
├── L5_2_services/                # 第三方集成
├── deployments/             # 部署
├── examples/                # 示例
├── bin/                     # 编译产物
├── tmp/                     # 临时文件
└── requirements/            # pip 依赖
```

### 12.2 关键目录职责

| 目录 | 职责 | 关键子目录 |
|------|------|-----------|
| `configs/` | 系统、模型、路径注册、运行时配置 | `current/`、`export/`、`resources/` |
| `data/` | 数据集、权重、检查点、知识图谱 | `datasets/`、`weights/`、`knowledge/` |
| `src/common/` | 共享层源代码（七层架构 L0-L5） | `L3_0_base/`、`L4_0_engines/`、`L5_0_core/`（23 个子包）、`L5_1_system/`、`L5_2_services/` |
| `src/systems/tiandao/` | 天道系统层（薄壳编排） | `runtime/system/`、`runtime/main.py` |
| `src/whole_brain/` | 全脑认知意识模型（魂） | `assembler/`、`state/` |
| `logs/` | 运行日志与输出生成物 | `output/`、`errors/` |
| `scripts/` | 清理、优化、维护等工具脚本 | — |

### 12.3 路径引用示例

```python
# ✅ 正确
config_path = "configs/config.yaml"
backup_path = "backups/"
output_path = "logs/output/"
weight_path = "data/weights/"

# ✅ 最优 - 通过 PathManager
from tiandao.utils.path_manager import get_configs_path
config_file = get_configs_path("config.yaml")

# ❌ 禁止
config_path = "config/config.yaml"
backup_path = "backup/"
```

### 12.4 与 §4 模块路径的交叉引用

本节的顶层目录命名受 [§十一](#十一根目录统一设计与白名单) 白名单约束。源代码内模块路径详见 [§4.3 Python 模块路径](#43-python-模块路径)。

---

## 十三、跨文档引用与附录

本附录列出所有命名字段在项目中的统一来源，防止不同文档或代码中出现不一致的引用。

### 13.1 目录名称统一来源

| 字段 | 唯一值 | 规范来源 |
|------|--------|---------|
| 根目录命名 | 见白名单 | §十一 |
| 配置路径 | `configs/` | §十一 / §4.1 |
| 备份路径 | `backups/` | §十一 |
| 权重路径 | `data/weights/` | §4.2 |
| 数据集路径 | `data/datasets/` | §4.2 |
| 输出路径 | `logs/output/` | §4.1 |
| Python 模块路径 | 见 23 个子包清单 | §4.3 |

### 13.2 系统与架构统一称谓

| 场景 | 唯一表达 | 来源 |
|------|---------|------|
| 中文正式名 | **天道系统** | §2 |
| 英文/代码名 | **Tiandao** | §2 |
| 项目仓库名 | **Tiandao-system** | §2 |
| Python 包名 | **tiandao** | §2 |
| 主架构名称 | **「七层金字塔沉积架构」** | §2 |

### 13.3 术语快速索引

| 术语 | 来源 | 说明 |
|------|------|------|
| 模块 ID 系统 | §4.3 | 命名空间格式 `tiandao.L5_0_core.xxx` |
| 路径注册表 | §4.1 | `configs/common/path/path_registry.yaml` |
| PathManager | §十二 | `get_configs_path()` 等统一入口 |
| 文档元数据 | §3.1 | 版本/日期/状态/维护者/关联规范 |
| 语义化版本 | §3.2 | MAJOR.MINOR.PATCH |

---

## 十四、动态配置管理

> 合并自 DYNAMIC_CONFIGURATION_MANAGEMENT.md（已废弃）。

### 14.1 概述

本系统提供统一的**动态依赖管理**和**动态路径管理**解决方案，确保：

1. 所有外部依赖版本从配置文件动态获取
2. 所有内部路径从配置中心动态解析
3. 消除代码中的硬编码版本号和路径
4. 支持 Python 3.8 到最新版（3.12+）

### 14.2 动态依赖管理

#### 14.2.1 配置文件

**文件位置**：[../configs/dependency_registry.yaml](../configs/dependency_registry.yaml)

**依赖分类**：

| 分类 | 依赖数 | 说明 |
|------|--------|------|
| `core` | 4 | 核心依赖（numpy, pyyaml, requests, psutil） |
| `ml` | 6 | 机器学习依赖（torch, torchvision, transformers 等） |
| `hardware` | 2 | 硬件加速依赖（Intel Extension, OpenVINO） |
| `data` | 8 | 数据处理依赖（opencv, Pillow, scipy 等） |
| `api` | 4 | API服务依赖（uvicorn, gunicorn, fastapi 等） |
| `dev` | 6 | 开发工具依赖（pytest, black, flake8, mypy 等） |
| `optional` | 11 | 可选依赖（onnxruntime, jax, mlflow 等） |

**依赖组**：

```yaml
groups:
  minimal:      # 最小化依赖（仅核心功能）
  standard:     # 标准依赖（包含 core, ml, data）
  full:         # 完整依赖（所有功能）
  development:  # 开发依赖（包含 core, dev）
```

#### 14.2.2 依赖解析器

**文件位置**：[../src\common\L5_1_system\initializer\resolver\dependency_resolver.py](../src\common\L5_1_system\initializer\resolver\dependency_resolver.py)

**核心功能**：

```python
from tiandao.L5_0_core.dependency_resolver import (
    get_version,           # 获取依赖版本约束
    is_available,         # 检查依赖是否可用
    import_dependency,    # 安全导入依赖
    safe_import,          # 安全导入（失败返回None）
    get_dependency_info,  # 获取依赖详细信息
    get_all_dependencies,# 获取所有依赖
    get_dependency_group, # 获取依赖组
    check_dependencies   # 检查所有依赖状态
)
```

**使用示例**：

```python
# 方式1: 安全导入（推荐用于可选依赖）
from tiandao.L5_0_core.dependency_resolver import safe_import
torch = safe_import('torch')

# 方式2: 检查可用性后再导入
from tiandao.L5_0_core.dependency_resolver import is_available, import_dependency
if is_available('torch'):
    torch = import_dependency('torch', 'PyTorch')

# 方式3: 获取版本约束
from tiandao.L5_0_core.dependency_resolver import get_version
torch_version = get_version('torch')  # '>=2.0.0'
```

#### 14.2.3 pyproject.toml 集成

**文件位置**：[../pyproject.toml](../pyproject.toml)

**依赖配置**：

```toml
[project]
requires-python = ">=3.8"

dependencies = [
    "numpy>=1.20.0",
    "pyyaml>=5.4.0",
    "requests>=2.25.0",
    "psutil>=5.9.0",
    "pandas>=2.0.0",
    "scipy>=1.7.0",
    "scikit-learn>=1.0.0",
]

[project.optional-dependencies]
ml = ["torch>=2.0.0", "torchvision>=0.15.0", ...]
cv = ["opencv-python>=4.0.0", "Pillow>=8.0.0", ...]
# ... 更多分组
```

**安装方式**：

```bash
# 最小安装（核心功能）
pip install .

# 安装特定功能组
pip install "tiandao[ml]"
pip install "tiandao[cv]"
pip install "tiandao[audio]"

# 完整安装（所有功能）
pip install "tiandao[full]"

# 开发模式安装
pip install "-e .[dev]"
```

### 14.3 动态路径管理

#### 14.3.1 配置文件

**文件位置**：[../configs/path_registry.yaml](../configs/path_registry.yaml)

**核心目录**：

| 路径名称 | 路径值 | 说明 |
|---------|--------|------|
| `data_root` | `data` | 数据文件根目录 |
| `configs` | `configs` | 配置文件目录 |
| `logs_root` | `logs` | 运行日志目录 |
| `backups_root` | `backups` | 备份目录 |

**数据子目录**（`data_*` 前缀键为规范主键，`*_dir` 通用键为历史别名，见 `legacy_alias` / `redirects_to`）：

| 路径名称 | 路径值 | 说明 |
|---------|--------|------|
| `data_models_dir` | `data/models` | 模型文件存储目录（`models_dir` 为历史别名） |
| `data_weights_dir` | `data/weights` | 模型权重目录（`weights_dir` 为历史别名） |
| `data_checkpoints_dir` | `data/checkpoints` | 模型检查点目录（`checkpoints_dir` 为历史别名） |
| `data_knowledge_dir` | `data/knowledge` | 知识图谱目录（`knowledge_dir` 为历史别名） |
| `data_audio_dir` | `data/audio` | 音频数据目录（`audio_dir` 为历史别名） |
| `data_video_dir` | `data/video` | 视频数据目录（`video_dir` 为历史别名） |
| `data_images_dir` | `data/images` | 图像数据目录（`images_dir` 为历史别名） |
| `data_datasets_dir` | `data/datasets` | 数据集目录（`datasets_dir` 为历史别名） |
| `cache_dir` | `data/cache` | 缓存目录（规范键） |
| `exports_dir` | `data/exports` | 导出数据目录（规范键） |

#### 14.3.2 路径解析器

**文件位置**：[../src/common/L2_0_tools/path/resolver.py](../src/common/L2_0_tools/path/resolver.py)

**核心功能**：

```python
from common.L2_0_tools.path.resolver import (
    get_resolver,          # 获取全局解析器（单例）
    resolve_path,          # 按 path_id 解析（支持子路径）
    get_configs_path,      # 配置文件路径（简化接口）
)
```

**使用示例**：

```python
from common.L2_0_tools.path.resolver import resolve_path

# 获取目录（规范键）
models_path = resolve_path('data_models_dir')    # → data/models

# 获取带文件名的完整路径
audio_file = resolve_path('data_audio_dir', 'recording.wav')
# 返回: data/audio/recording.wav
```

### 14.4 环境检查工具

#### 14.4.1 环境检查脚本

**文件位置**：[../scripts/check_environment.py](../scripts/check_environment.py)

**使用方式**：

```bash
python scripts/check_environment.py
```

**输出示例**：

```
============================================================
 Tiandao 系统环境检查
============================================================

依赖检查:
  总计依赖: 41
  已安装: 34 (82.9%)
  缺失: 7 (可选)

按分类:
  [OK] core       | 4/ 4 (100.0%)
  [OK] ml         | 6/ 6 (100.0%)
  [OK] data       | 8/ 8 (100.0%)
  ...

路径配置:
  [OK] data/models 存在
  [OK] logs 存在
  ...

============================================================
[OK] 环境配置完整，所有必需依赖已安装
============================================================
```

#### 14.4.2 生成 requirements.txt

**文件位置**：[../scripts/generate_requirements.py](../scripts/generate_requirements.py)

**使用方式**：

```bash
# 生成标准依赖
python scripts/generate_requirements.py --group standard --output requirements.txt

# 生成完整依赖
python scripts/generate_requirements.py --group full --output requirements_full.txt

# 生成核心依赖
python scripts/generate_requirements.py --group core --output requirements_core.txt
```

#### 14.4.3 使用示例

**文件位置**：[../scripts/example_dependency_usage.py](../scripts/example_dependency_usage.py)

运行示例：

```bash
python scripts/example_dependency_usage.py
```

### 14.5 Python 版本兼容性

#### 14.5.1 支持的版本

| Python 版本 | 支持状态 |
|-----------|---------|
| 3.8 | 完全支持 |
| 3.9 | 完全支持 |
| 3.10 | 完全支持 |
| 3.11 | 完全支持 |
| 3.12+ | 完全支持 |

#### 14.5.2 pyproject.toml 配置

```toml
[project]
requires-python = ">=3.8"

[tool.black]
target-version = ['py38', 'py39', 'py310', 'py311', 'py312']

[tool.mypy]
python_version = "3.8"
```

### 14.6 配置同步机制

#### 14.6.1 两套配置的关系

| 文件 | 用途 | 说明 |
|------|------|------|
| `pyproject.toml` | pip 安装 | setuptools 标准格式 |
| `configs/common/registries/dependency_registry.yaml` | 运行时解析 | 动态检查依赖状态 |

#### 14.6.2 同步原则

1. **版本约束一致**：两个文件中的依赖版本约束必须一致
2. **分组一致**：可选依赖分组必须一致
3. **优先级**：`pyproject.toml` > `dependency_registry.yaml`

### 14.7 最佳实践

#### 14.7.1 代码中使用依赖

```python
# 错误：硬编码版本
import torch  # 无法追踪版本要求

# 正确：使用 safe_import
from tiandao.L5_0_core.dependency_resolver import safe_import
torch = safe_import('torch')
if torch is None:
    print("警告: PyTorch 未安装")
```

#### 14.7.2 代码中使用路径

```python
# 错误：硬编码路径
model_path = 'models/my_model.pth'

# 正确：使用路径解析器
from tiandao.L5_0_core.path.path_resolver import get_models_dir
model_path = get_models_dir('my_model.pth')
```

#### 14.7.3 检查环境状态

```python
from tiandao.L5_0_core.dependency_resolver import check_dependencies

status = check_dependencies()
if status['missing'] - status['optional_missing'] > 0:
    print("警告: 缺少必需依赖")
```

### 14.8 常见问题

**Q1: 如何添加新的依赖？**

1. 在 `configs/common/registries/dependency_registry.yaml` 中添加依赖定义
2. 在 `pyproject.toml` 的对应分组中添加依赖
3. 在代码中使用 `safe_import()` 或 `import_dependency()`

**Q2: 如何添加新的路径配置？**

1. 在 `configs/common/path/path_registry.yaml` 中添加路径定义
2. 在 `src/common/L2_0_tools/path/resolver.py` 中添加快捷函数
3. 在代码中使用 `get_path()` 或对应的快捷函数

**Q3: 如何调试导入问题？**

```bash
# 启用详细日志
$env:TIANDAO_IMPORT_LOG_LEVEL = "DEBUG"
python scripts/check_environment.py
```

### 14.9 变更记录（原 DYNAMIC_CONFIGURATION_MANAGEMENT.md）

| 日期 | 版本 | 变更内容 |
|------|------|---------|
| 2026-05-26 | 1.0.0 | 初始版本，包含动态依赖和路径管理系统 |

---

## 变更记录

| 日期 | 版本 | 变更 | 作者 |
|------|------|------|------|
| 2026-07-15 | v-next | 统一层数体系为七层金字塔 L0~L6（与 PYRAMID_DEPOSITION_ARCHITECTURE.md 和 layers.yaml 一致） | 架构组 |
| 2026-05-26 | v2.1.0 | 合并 DYNAMIC_CONFIGURATION_MANAGEMENT.md 为 §十四 动态配置管理；统一所有章节编号与路径引用 | 架构组 |
| 2026-05-26 | v2.0.0 | 合并 NAMING_STANDARDS.md、CONFIG_DIRECTORY_UNIFIED_DESIGN.md、PROJECT_STRUCTURE_GUIDE.md 核心内容为 §十 至 §十三；新增跨文档引用附录 | 架构组 |
| 2026-05-26 | v1.0.0 | 初始版本，固化系统命名、文档模板、路径与术语标准 | 架构组 |
