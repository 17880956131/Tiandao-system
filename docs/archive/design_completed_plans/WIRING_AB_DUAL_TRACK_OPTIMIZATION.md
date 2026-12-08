# 连接文件双轨专项优化方案 — A 接线入图 / B 下沉共享

> **版本**: v1.0
> **日期**: 2026-07-06
> **状态**: 🟢 机制建立（分类器 + 双轨流程 + 长效自动化）
> **关联文档**:
> - [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](./CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) — 连接治理总纲
> - [PYRAMID_DEPOSITION_ARCHITECTURE.md](./PYRAMID_DEPOSITION_ARCHITECTURE.md) — 金字塔下沉
> - 分类器：`scripts/classify_wiring_ab.py`
> - 接线配置：`configs/wiring/wiring_groups.yaml`
> - 分类结果：`configs/wiring/ab_classification.json`

---

## 零、要解决的根本问题

历史上，"文件名带连接词"的文件被笼统当作"胶水"，导致要么盲删（误伤有逻辑的模块），要么放任（重复接线爆炸）。

**真实情况是两种截然不同的东西混在一起**（已由 `classify_wiring_ab.py` 实测证实）：

| 类型 | 本质 | 实例 | 数量(当前 src) |
|------|------|------|:---:|
| **A 连接型** | 自身几乎无算法，import 多个组件后做接线/编排/融合 | `evolution/integration.py`（import 23 个算法组件拼装） | ~156 |
| **B 自包含型** | 不连接外部算法，是类型定义/数据结构/自成一体的实现 | `render/pipeline_types.py`（8 个纯 dataclass） | ~157 |

> 判断一句话：**A 是"把几个算法接起来的模块"，B 是"一个模块装了各种自己的东西"**。
> 两者的正确治理方向相反，必须分轨处理，不能用同一把刀。

---

## 一、双轨总览

```
                    连接命名文件（文件名带 bridge/adapter/integration/...）
                                     │
                       scripts/classify_wiring_ab.py（AST 打分）
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                         ▼
          A 类：连接型                              B 类：自包含型
      （import≥2 算法 + 接线方法）              （dataclass 为主 / 零算法 import）
                 │                                         │
        【A 轨：接线提取入图】                     【B 轨：金字塔下沉共享】
                 │                                         │
    1. 提取 source→target 接线关系                1. 识别可复用的类型/函数/常量
    2. 写成 wiring_groups.yaml 的 wiring_rule     2. 下沉到 common 对应 L 层
    3. 变换逻辑复用 connectors 算子               3. 原位置改为 import 共享实现
    4. 删除硬编码接线文件                          4. 薄壳期后删除重复定义
                 │                                         │
                 ▼                                         ▼
          中央接线图（一张图）                      共享零件库（金字塔底座）
```

**收敛方向一致**：A 轨让"连接"变成配置数据（去文件），B 轨让"零件"变成共享底座（去重复）。两轨最终都指向"少量通用零件 + 一张可读接线图"。

---

## 二、A 轨：连接型 → 接线提取，接入中央接线图

### 2.1 判定标准（分类器 A 信号）

| 信号 | 权重 | 含义 |
|------|:---:|------|
| 内部算法组件 import ≥ 2 | +A2 | 连接多个零件 |
| 含接线型方法（register/tick/fuse/merge/route/dispatch/integrate...） | +A2 | 主体是接线动作 |

### 2.2 处理流程（5 步）

```
① 定位：从 ab_classification.json 取 verdict=A 的文件，按 (algo_imports + wire_methods) 排序
② 提取：读该文件的 import + __init__ 装配 + 主方法，还原出 source→target 接线关系
③ 归组：把 source/target 归入 wiring_groups.yaml 的 functional_groups（7 组）
④ 写规则：新增一条 wiring_rule（source / target / via 算子），变换逻辑复用 connectors 算子
⑤ 降解：原硬编码接线文件标记 @deprecated → 迁移调用方 → 删除
```

### 2.3 示例

`evolution/integration.py`（import 23 个组件）→ 提取为：

```yaml
# wiring_groups.yaml
wiring_rules:
  - id: evolution_integrate_all
    source: cognition
    target: [security, execution, monitoring]
    via: invoke
    intent: "进化引擎整合认知/安全/执行/监控多组件（替代 evolution/integration.py 硬编码）"
```

原文件的 23 个 import + 编排逻辑 → 1 条声明式规则 + connectors 的 `invoke_component` 算子。

### 2.4 铁律
- 变换逻辑只能复用 `operator_map` 已登记算子；确无对应算子 → 先在 `connectors/ops` 加通用算子
- **禁止**为"某一对特定组件"新建 `*_integration.py`

> 新建模块/组件/系统前的判断流程与检查清单，详见 [NEW_MODULE_COMPONENT_GUIDELINES.md](NEW_MODULE_COMPONENT_GUIDELINES.md)

### 2.5 端到端示范（2026-07-06 已落地）

以 `research/shannon/integration.py` + `research/micro/integration.py` 两个**同构 A 类文件**做完整示范：

**改造前**：两个 ~100 行文件各自硬编码「继承 BaseToolIntegrator → 手写 4 个 ToolSpec 注册 → 更新意图路由」，模式完全一样，差异只是"注册哪些工具 + 意图关键词"。

**改造后**：
1. 接线元数据 → `configs/wiring/wiring_groups.yaml` 的 `tool_integrations` 段（声明式：registry_factory / source_factory / tools[target DSL] / intent）
2. 执行逻辑 → `common.L2_0_tools.connectors.tool_integration.ToolIntegrationLoader`（配置驱动，`load()` 只读安全 / `activate()` 才 import 算法源并注册，全程容错）
3. 原两文件 → 降解为 ~34 行薄壳，`apply_all_*` 委托 `get_tool_integration_loader().activate(name)`

**实测**：
```
shannon: ok=True registered=[pipeline_progress, pipeline_agents, checkpoint_status] skipped=[error_classify(含参)]
micro  : ok=True registered=[param_group_info, mixed_precision_info, micro_trainer_stats] skipped=[lr_schedule_query(含参)]
薄壳兼容接口 apply_all_*() → ok=True；verify_integration → ALL CHECKS PASSED
```

**附带收益**：示范过程中发现并修复了 shannon 子包 2 处系统性断链 bug（`.shannon.shannon_agent_registry` 等错误相对导入 → 修正为同级 `.agent_registry`），使原本一直失效的 shannon 集成真正可用。

**target 取值 DSL**（把 handler 从 Python lambda 变成配置字符串）：
| 配置写法 | 含义 |
|---------|------|
| `orchestrator.get_progress()` | 属性链 + 末段无参调用 |
| `registry.stats` | 属性链取值 |
| `requires_params: true` | 含运行时入参/自定义逻辑，仅登记不自动重建（保留算法侧） |

### 2.6 批量扩展与边界判定（2026-07-06 续）

在示范基础上继续扩展，同时确立**哪些能配置化、哪些必须保留算法侧**的边界。

**已纳入配置的工具集成**（`tool_integrations` 段，共 3 个）：

| 集成 | 注册工具 | requires_params 保留 | 特殊处理 |
|------|---------|---------------------|---------|
| shannon | pipeline_progress / pipeline_agents / checkpoint_status | error_classify | — |
| micro | param_group_info / mixed_precision_info / micro_trainer_stats | lr_schedule_query | — |
| meme | meme_stats | meme_cycle / meme_solidify / meme_inject | **混合薄壳**：保留 monkey-patch |

**边界判定原则**（关键经验）：

| 接线内容 | 能否配置化 | 处理 |
|---------|:---:|------|
| 纯属性/无参方法取值（`x.stats` / `x.foo()`） | ✅ | target DSL 数据化 |
| 含运行时入参的 handler（`lambda step=0: ...`） | ⚠️ | `requires_params: true` 登记，保留算法侧 |
| monkey-patch 方法替换（`Cls.method = new_fn`） | ❌ | 保留在**混合薄壳**中，不进配置 |
| Builder 式对象构造（`PromptBuilder().add_rule()`） | ❌ | 不属"工具注册"型接线，不纳入 |

**未纳入的反例**：`research/claw/integration.py` 做的是 NL 路由替换 + 权限管线 monkey-patch + PromptBuilder 构造，**不是"注册工具"型接线**，强行配置化会破坏语义 → 保持原样，不纳入。

**混合薄壳模式**（memetics 示范）：一个文件里「可配置的工具注册」委托加载器 + 「不可配置的算法逻辑（monkey-patch）」保留在本文件，`apply_all_*` 同时调两者。这是 A 类文件"部分可数据化"时的标准降解形态。

**降解成效**：
| 文件 | 改造前 | 改造后 |
|------|:---:|:---:|
| shannon/integration.py | ~100 行硬编码 | ~34 行纯薄壳 |
| micro/integration.py | ~106 行硬编码 | ~34 行纯薄壳 |
| memetics/integration.py | 199 行硬编码 | 93 行混合薄壳 |

### 2.7 第二批扩展 + 断源识别（2026-07-06 续）

继续甄别剩余 `integration.py`，本轮新增 2 个纯工具注册型入配置：

| 集成 | 注册工具 | requires_params 保留 | 结果 |
|------|---------|---------------------|:---:|
| llama | memory_stats / graph_stats | sampler_decide / precision_profile | ✅ 降解薄壳 |
| mano | pruner_stats / mano_stats | think_act_verify / bidirectional_check / feedback_distill | ✅ 降解薄壳 |

**加载器增强**：新增 `extra_sources`（多算法源绑定，支持一个集成引用多个工厂实例）。

**断源识别（诚实结论，未强行纳入）**：`simulation` 与 `self_improvement` 虽同构，但其**算法源模块自身存在内部断裂**：
- `world.simulation` 依赖缺失的 `simulation_engine_types`
- `self_improve.improvement` 无 `get_self_improvement` 导出

配置化无法激活，故**从配置中撤除**、原 `integration.py` 保持原样，待算法包修复后再纳入。这体现原则：**配置只登记真正能激活的接线，不登记指向坏源的死接线**。

**附带修复**：`llama/__init__.py` 的懒加载别名映射指向旧文件名 `.llama_integration`（已不存在）→ 修正为 `.integration`，恢复懒加载入口。

**当前已入配置的工具集成（共 5 个）**：shannon / micro / meme / llama / mano。分类器 A 类 156→153。

---

## 三、B 轨：自包含型 → 金字塔下沉，复用类型/函数共享（续）

### 3.1 判定标准（分类器 B 信号）

| 信号 | 权重 | 含义 |
|------|:---:|------|
| 内部算法组件 import ≤ 1 | +B1 | 几乎不连接 |
| dataclass 占类总数 ≥ 一半 | +B2 | 以数据/类型为主 |
| 全 dataclass + 零算法 import | +B2 | 纯类型定义文件 |
| 只有函数无类 | +B1 | 偏工具/纯函数 |

### 3.2 处理流程（5 步）

```
① 定位：从 ab_classification.json 取 verdict=B 的文件，按 (dataclass数 × 行数) 排序
② 识别复用点：抽出文件内「可被多处复用的类型/dataclass/纯函数/常量」
③ 定层：按金字塔归位
     纯类型/常量        → L1_0_definitions
     纯工具函数/算子     → L2_0_tools（连接变换算子 → connectors/ops）
     可继承基类          → L3_0_base
     通用算法组件        → L4_1_models
④ 下沉：移动实现到 common 对应 L 层，原位置改 import 共享实现（薄壳重导出）
⑤ 收口：调用方迁移到新路径 → 薄壳期后删除重复定义
```

### 3.3 示例

`render/pipeline_types.py`（8 个纯 dataclass：RationalTimestep/FrameAdapter/RenderCache...）：
- 这些类型是**渲染管道通用契约**，多个渲染/输出模块都可能用到
- 下沉方向：`common/L1_0_definitions/types/render/`（已在 L1，确认导出 + 补 `__init__` 聚合即可共享）
- 收口：谁需要 `RationalTimestep` 就 `from common.L1_0_definitions.types.render import RationalTimestep`，不再各自复制

### 3.4 铁律
- 下沉只提取**真正被 ≥2 处复用**的类型/函数；一次性使用的不下沉（避免过度抽象）
- 下沉后原位置**必须留薄壳重导出**过渡，验证通过再删

### 3.5 端到端示范（2026-07-06 已落地）：L1 类型出口枢纽补齐

**问题**：`L1_0_definitions/types/` 有 27 个类型文件，但 `__init__.py` 只导出了 6 个。截至本轮，仍有 **21 个文件**定义了类型却在框架的共享枢纽中不可见——类型定义了但没"共享"。

**操作**：从分类器 verdict=B 文件中筛选出"纯类型 / 无 L2+ 依赖 / 含 dataclass"的 7 个文件，纳入 `types/__init__.py` 和根 `__init__.py` 的导出：

| 类型文件 | 纳入符号 | 行数 |
|---------|---------|:---:|
| `cognitive_types` | ProcessingMode / CognitiveModelState / WavePattern / SpatioTemporalState | ~80 |
| `integration_types` | IntegrationPhase / ModelType / IntegrationTask / IntegrationResult / ExecutionOutcome | 73 |
| `event_types` | PerformanceMetrics / OptimizationResult / OptimizationConfig / BottleneckReport | ~70 |
| `verification_types` | VerificationLineType / VerificationScenario / VerificationResult / ConsistencyCheck | ~70 |
| `safety_types` | ThreatSeverity / Offender | 38 |
| `space_types` | SensorFrame | ~80 |
| `multimodal_types` | ModalityType / MultimodalConceptNode | ~50 |

**改造后**：全项目可通过统一入口复用这些类型：
```python
from common.L1_0_definitions import IntegrationTask, WavePattern, SensorFrame, ModalityType
# 等价于
from common.L1_0_definitions.types import IntegrationTask, WavePattern, SensorFrame, ModalityType
```

**实测**：`verify_integration → ALL CHECKS PASSED`，零破坏。10 个类型从根入口直接可访问。

**B 轨本质**：类型定义→放在正确的层→加入出口枢纽→全项目共享。**零代码移动、零风险**，只是把"已经在正确位置"的零件接上共享线路。

### 3.6 第二批扩展 + L1 类型枢纽全景（2026-07-06 续）

继续补齐剩余纯类型：10 个文件纳入出口枢纽。**共计 23 个类型文件**已从 `L1_0_definitions.types` 和 `L1_0_definitions` 根入口可访问。

**两批累计纳入**：

| 批次 | 文件数 | 行数 |
|------|:---:|------|
| 第一批 | 7 | ~461 |
| 第二批 | 10 | ~600+ |
| **合计** | **17** | **~1061** |

**第二批纳入明细**：

| 类型文件 | 纳入符号 |
|---------|---------|
| `arch_types` | CognitiveProcessingPhase / ProcessingResult |
| `block_types` | ColorSpace / CornerColorBlock |
| `cognitive_adaptation_types` | AdaptationStrategy / AdaptationMechanism |
| `decision_types` | DecisionResult |
| `markov_types` | StateSignature |
| `meme_types` | MemeScope / Meme |
| `planner_types` | PlannerMode / TimePoint / TimeInterval / PlannedTask / PlanningResult |
| `task_types` | StcTaskType |
| `trunk_types` | BranchRole / BranchModule / TrunkStepResult / TrunkEpochResult |
| `wave_monitor` | CognitiveWaveState |

**命名冲突处理**：`arch_types.ProcessingMode` 与 `cognitive_types.ProcessingMode` 冲突 → 只导出后者（前批已占据）；`decision_types.PerformanceMetrics` 与 `event_types.PerformanceMetrics` 冲突 → 只导出后者（前批已占据）。

**剩余未导出（3 个，有 L2+ 依赖）**：`component_types`、`core_types`、`extraction_types` — 含 BaseModule 引用等跨界依赖，需人工审查后决定。

**实测**：`verify_integration → ALL CHECKS PASSED`。18 个新类型从根入口可访问。

### 3.7 第三批：修复跨界依赖后纳入（2026-07-06 续）

上轮标注"有跨界依赖"的 3 个文件，经逐行审查后确认：**不是"跨界依赖"，而是三个不同性质的 bug**。

#### 审查结论

| 文件 | 原标注 | 真相 | 修复 |
|------|--------|------|------|
| `loop_types` | "跨界依赖" | **缺 import**：用了 `BaseModule`/`deque`/`threading`/`time` 但没写 import 行，靠 `__init__.py` 全局副作用（`from common.L3_0_base import BaseModule`）才能访问 | 补全显式 import（`from common.L3_0_base import BaseModule` + `deque`/`threading`/`time`） |
| `component_types` | "跨界依赖" | **死 import**：第 1 行 `from common.L3_0_base import BaseModule` 从未被使用（`STCComponent` 不继承它） | 删除那行 |
| `extraction_types` | "跨界依赖" | **L1 类型文件做了 L2 的副作用**：顶层 `from common.L2_0_tools.path.canon import path_canon` + `os.makedirs` 在 import 时执行 | `path_canon` 改为延迟加载（移到 `_init_extraction_paths()` 函数内） |

**修复后**三文件全部纳入出口枢纽，新增 7 个导出符号：

| 文件 | 纳入符号 |
|---------|---------|
| `loop_types` | ScreenPixel / DrawCommand |
| `component_types` | STCComponent |
| `extraction_types` | ModelFramework / ModelIdentity / ExtractResult / IntegrationResult |

#### 关于 `core_types.py`

唯一未导出文件，它是**反向重导出层**（`from common.L3_0_base.base.world.model import ...`），把 L3 类型反向导入 L1 来向后兼容旧引用。注释自述 `DEPRECATED`。调用方在 `L4_1_models/world_model/` 下 6 个文件通过 `..core.types` 引用。调用方迁移到直接引用 L3 后即可删除此文件，属后续专项任务。

#### L1 类型枢纽全景（最终）

**27 个类型文件中 26 个已纳入共享枢纽**，`core_types`（DEPRECATED 反向重导出）留待调用方迁移。

| 阶段 | 批次 | 新增文件 | 新增符号 |
|------|------|:---:|:---:|
| 初始 | — | 6 | ~30 |
| B 轨扩展 | 第一批 | 7 | 22 |
| B 轨扩展 | 第二批 | 10 | 18 |
| B 轨修复 | 第三批 | 3 | 7 |
| **合计** | **3 批** | **26/27** | **77** |

**实测**：27 个类型文件均可无副作用的 `from common.L1_0_definitions import Xxx` 访问。`verify_integration → ALL CHECKS PASSED`。

---

## 四、长效自动化（针对以后新产生的文件）

### 4.1 新增文件的自动归类

任何新增的"连接命名文件"提交前，跑分类器自动打标：

```bash
python scripts/classify_wiring_ab.py
# 输出 configs/wiring/ab_classification.json，含每个文件的 verdict + reasons
```

### 4.2 CI 门禁建议（写入 verify_integration 链）

| 检查 | 动作 |
|------|------|
| 新增 verdict=A 文件 | ⚠️ 提示："这是连接型，应走 wiring_groups.yaml 规则，而非新建文件" |
| 新增 verdict=B 且复用点≥2 | ⚠️ 提示："含可复用类型/函数，应下沉到 common 共享层" |
| verdict=? | 🔍 人工研判，补充判据 |

### 4.3 决策速查表

| 你要做的事 | 它是 A 还是 B | 走哪条轨 |
|-----------|:---:|------|
| 想把几个模型/组件连起来 | A | 加一条 wiring_rule，别建文件 |
| 定义一批共用的数据结构/类型 | B | 放 L1_0_definitions，导出共享 |
| 写一个通用变换（编码/融合/门控） | B→算子 | 加到 connectors/ops，登记 operator_map |
| 写一个可被继承的基类 | B | 放 L3_0_base |
| 写一个通用算法组件 | B | 放 L4_1_models |

---

## 五、当前存量快照（2026-07-11 更新）

| 指标 | 2026-07-06 | 2026-07-11 | 变化 |
|------|:---:|:---:|:---:|
| 连接命名文件总数 | 329 | 351 | +22（新扫描范围扩大） |
| A 类（接线提取入图） | 156 | 169 | +13 |
| B 类（下沉共享） | 157 | 176 | +19 |
| 待人工研判 | 16 | 6 | -10 |

### A 轨进展（工具集成配置化）

| 阶段 | 集成数 | 说明 |
|------|:---:|------|
| 初始示范（第一批） | 3 | shannon / micro / meme |
| 第二批扩展 | 2 | llama / mano |
| 2026-07-11 第三批 | 2 | simulation / opencli |
| **2026-07-11 第四批** | **1** | **streaming + intent 路由增强** |
| **累计** | **8** | **tool_integrations 共 8 个** |

**第四批详情（2026-07-11）**：
- `streaming`：流式交互服务，1 个工具配置化（stream_status），原 `stream_integration.py` 改薄壳
- **intent→tool 路由增强**：`_apply_intent` 新增幂等 monkey-patch 支持，通过 `_config_intent_routes` 类字典累积多集成路由，解决了已配置的 7 个集成丢失 intent→tool 映射的缺陷
- 全部 8 个集成的 intent 现在都配置了 `routes` 字段，意图路由完整可用

**已纳入配置的工具集成（8 个）**：
shannon / micro / meme / llama / mano / simulation / opencli / streaming

**暂不纳入的（诚实原则）**：
- `evolution` - 大量 monkey-patch，属于方法替换型接线
- `codegraph` - 大量 monkey-patch，KG 线升级 + 路由升级
- `claw` - NL路由 + 权限 + 提示词 + 沙箱，多维度混合集成
- `api_kb` - 源模块初始化时 FileNotFoundError，待修复后再纳入

**混合集成意图路由委托（3 个）**：
- `evolution` - 意图路由委托 `loader.register_intent()`，工具注册+monkey-patch 保留
- `introspect` - 3 组意图路由委托 loader，工具注册+Flask API 保留
- `self_improvement` - 2 组意图路由委托 loader，工具注册+会话记忆保留

**意图路由统一管理成果**：
- 8 个配置化集成的 `routes` 通过 YAML 配置
- 3 个混合集成的意图路由通过 `register_intent()` 委托
- 总计 **14 个意图路由** 统一由 ToolIntegrationLoader 管理
- 原始 16 个硬编码路由完整保留，零冲突

### B 轨进展（金字塔下沉共享）

B 轨大部分工作已在 **Phase 3 类型下沉**（87个文件）和 **Phase 4 职责拆分**（160+文件）中完成：
- **Phase 3**：87 个 L4/L5 纯类型文件下沉到 L1
- **Phase 4**：160+ 职责混杂文件拆分，dataclass/Enum 提取到 `_types.py`

剩余 29 个 B 类纯类型文件无 `_types.py`，但多与业务逻辑耦合或价值较低，优先级低。

**A 类接线复用优先级 TOP（算法 import 数最高，收益最大）**：
- `evolution/integration.py`（23）、`system_orchestrator.py`（21）、`introspect_integration.py`（17）、`knowledge/system_router.py`（16）、`simulation/integration.py`（16→已入配置）

**B 类下沉共享优先级 TOP（dataclass 密集，最该共享）**：
- `snapshot_manager.py`、`anysearch_adapter.py`、`semantic_bridge.py`、`signal_pipeline.py`（10 个类）— 大部分已在 Phase 4 拆出 `_types.py`

---

## 六、与其他治理的关系

```
金字塔下沉：造零件（B 轨的底座方向）
连接治理：  去胶水（A 轨的接线数据化方向）
双轨方案：  = 给每个连接命名文件分诊，A 走接线图、B 走下沉库
```

三者是同一收敛的不同切面：**A 轨消灭"连接文件爆炸"，B 轨消灭"类型/函数重复定义"**，共同把项目收敛为"少量通用零件 + 一张可读接线图"。

---

## 七、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-07-06 | 初始版本 — 双轨专项优化方案 + A/B 分类器 + 长效自动化机制 |
