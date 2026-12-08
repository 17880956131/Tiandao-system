# 脑区工作流动态扩展机制专项案例

> **文档版本**：v1.0.0
> **日期**：2026-07-31
> **状态**：Phase 1-4 全部落地（核心机制 + 内置 Skill + 学习型 Skill 产出 + 组合 Skill 编排）
> **优先级**：P1（脑区扩展能力的关键基础）
> **关联设计**：[脑区工作流动态扩展专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/脑区工作流动态扩展专项方案.md)
> **关联案例**：[认知梯度形成机制专项案例](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/COGNITIVE_GRADIENT_FORMATION_CASE.md)、[双脑体工作流分工专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/双脑体工作流分工专项方案.md)

---

## 一、问题陈述

### 1.1 核心诉求

> 脑区工作流（左右脑体）的增加和减少上，该如何设计有效的机制？
> 比如新学到的新的工作流机制和高级功能（建立在感知之上的搭建），都是通过 skills 来构建工作流和加载、卸载这些。

### 1.2 问题本质

现有系统的脑区工作流是**静态硬编码**的：
- 工作流 = 写死在 `dynamic.py` 中的函数调用链
- 新增工作流 = 修改核心代码 + 重新启动
- 卸载工作流 = 改代码删函数
- 组合工作流 = 再写一段硬编码

这与人脑的学习机制完全相反——人脑通过"学习新技能"扩展能力，不改变脑区结构，只增加新的功能模块。

### 1.3 现有机制核查

| 机制 | 位置 | 现状 | 缺口 |
|---|---|---|---|
| SkillOrchestrator | [orchestrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/feature_assembler/orchestrator.py) | 配置驱动编排 | 静态配置，不支持运行时动态加载/卸载 |
| SelfOptimizingWorkflowExecutor | [optimization.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_1_models/cognitive/workflow/self/optimization.py) | 工作流自优化 | 只优化已有工作流，不能新增工作流 |
| Hemisphere | [hemisphere.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/corpus_callosum/hemisphere.py) | 偏侧化+处理器 | 处理器是单个 Callable，不支持多工作流 |
| CorpusCallosum 纤维束 | [tract.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/corpus_callosum/tract.py) | 8 条标准纤维束 | 纤维束预定义，不支持动态注册数据流 |

**核心缺口**：缺少"工作流即 Skill"的动态注册/加载/卸载/组合机制。

---

## 二、设计理念

### 2.1 核心隐喻：脑区工作流 = 可插拔 Skill

```
传统编程思维:
  工作流 = 硬编码在代码中的函数调用链
  新增工作流 = 修改代码 + 重新编译

天道设计思维:
  工作流 = 可插拔的 Skill（独立模块）
  新增工作流 = 注册一个新 Skill 到工作流注册表（不改核心代码）
  卸载工作流 = 从注册表移除 Skill（释放资源）
  组合工作流 = Skill 之间的数据流编排
```

### 2.2 与人脑的对应

| 人脑机制 | 天道对应 | 说明 |
|---|---|---|
| 脑区（Brodmann area） | Hemisphere | 功能分区（认知/感知） |
| 神经通路 | Tract（纤维束） | 脑区间数据通道 |
| 学习新技能 | 加载新 Skill | 不改变脑区结构，新增技能模块 |
| 技能熟练 | Skill 自优化 | SelfOptimizingWorkflowExecutor |
| 遗忘 | 卸载 Skill | 释放资源 |
| 技能组合 | Skill 编排 | CompositeSkill |

### 2.3 与传统 AI 系统调用 Skill 的区别

用户在讨论中提出关键疑问：**传统 AI 系统怎么调用 Skill？**

| 维度 | 传统 AI Agent 框架 | 天道脑区工作流 |
|---|---|---|
| Skill 的载体 | 外部函数/工具 API | 脑区内的工作流模块 |
| Skill 的执行 | LLM 调用外部工具 | Hemisphere 处理器直接执行 |
| Skill 的状态 | 无状态（每次重新调用） | 有状态（激活/停用/统计） |
| Skill 的组合 | Prompt 编排 | CompositeSkill 数据流编排 |
| Skill 的学习 | 重新训练 LLM | 训练达阈值自动产出新 Skill |
| Skill 的资源管理 | 无 | 遗忘机制（LRU + 低成功率） |

**关键差异**：天道不是"LLM 调用 Skill"，而是"脑区内的 Skill 自己运行"。Skill 是脑体内部的神经回路，不是外部工具。

---

## 三、核心机制实现

### 3.1 WorkflowSkill 基类

**文件**：[skill_base.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/skill_base.py)

所有脑区工作流的统一接口，采用模板方法模式：

```python
class WorkflowSkill(BaseModule):
    """工作流技能基类 — 所有脑区工作流的统一接口

    生命周期:
      register (factory) → activate (实例化+注册到脑区) → execute → deactivate (释放)
    """

    # ── 子类必须覆盖的类属性 ──────────────────────────────────
    SKILL_ID: str = ""           # 唯一标识（如 "builder_reviewer"）
    SKILL_NAME: str = ""         # 人类可读名
    SKILL_VERSION: str = "1.0.0"
    SKILL_LAYER: str = "L4"      # 所在脑层级（L1-L5）

    # ── 依赖声明 ──────────────────────────────────
    REQUIRED_HEMISPHERES: List[str] = []  # 如 ["left", "right"]
    REQUIRED_TRACTS: List[str] = []       # 如 ["semantic", "memory"]
    PRIORITY: int = 50                    # 接线优先级（硬约束 L18）

    # ── Skill 类型 ──────────────────────────────────
    SKILL_TYPE_BUILTIN = "builtin"        # 内置 Skill
    SKILL_TYPE_LEARNED = "learned"        # 学习型 Skill
    SKILL_TYPE_COMPOSITE = "composite"    # 组合 Skill
    SKILL_TYPE: str = SKILL_TYPE_BUILTIN

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # 激活状态、执行统计、资源句柄
        self._activated: bool = False
        self._execution_count: int = 0
        self._success_count: int = 0
        self._failure_count: int = 0
        self._last_executed_at: float = 0.0
        self._last_failure_reason: Optional[str] = None
        self._resources: Dict[str, Any] = {}

    # ── 生命周期（模板方法，子类重写 hook）──────────────────
    def activate(self, corpus_callosum, hemispheres) -> bool:
        """激活：检查依赖 → 调用 _on_activate → 标记 _activated"""
        # 1. 检查 REQUIRED_HEMISPHERES 可用
        # 2. 检查 REQUIRED_TRACTS 可用（用 list_tracts 公开 API，回退 _tracts）
        # 3. 调用子类 _on_activate(cc, hemispheres)
        # 4. 标记 _activated = True

    def deactivate(self) -> bool:
        """停用：调用 _on_deactivate → 释放资源 → 标记 _activated=False"""

    def execute(self, input_data: Any) -> Any:
        """执行：检查激活 → 调用 _execute → 更新统计"""
        # 失败记录 _last_failure_reason，不静默 try/except
```

**关键设计点**：
1. **模板方法**：`activate`/`deactivate`/`execute` 是模板方法，子类只重写 `_on_activate`/`_on_deactivate`/`_execute` 三个 hook。
2. **依赖声明**：通过 `REQUIRED_HEMISPHERES` 和 `REQUIRED_TRACTS` 显式声明依赖，激活前检查，缺则失败记日志。
3. **纤维束检查兼容**：优先用公开 API `list_tracts()`，回退到 `_tracts` 属性（修复历史问题）。
4. **执行统计**：自动记录执行次数/成功/失败/最后执行时间，供遗忘机制判断。

### 3.2 WorkflowRegistry 注册表

**文件**：[registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/registry.py)

动态管理所有脑区工作流 Skill，三层状态：

```python
class WorkflowRegistry(BaseModule):
    """工作流技能注册表 — 动态管理所有脑区工作流

    三层状态:
      _skill_factories:       已注册的 Skill 类（延迟实例化，不占资源）
      _skill_default_configs: Skill 默认 config（依赖注入用）
      _active_skills:         已激活的 Skill 实例（OrderedDict，LRU 排序）
      _activation_failures:   激活失败记录（skill_id → 失败原因）
      _activation_log:        激活/停用事件日志（最近 N 条，审计用）
    """

    # ── 遗忘机制阈值 ──────────────────────────────────
    DEFAULT_INACTIVE_DAYS = 30         # 30天未执行 → 自动停用
    DEFAULT_LOW_SUCCESS_RATE = 0.2     # 成功率 < 20% → 标记待优化
    DEFAULT_MEMORY_PRESSURE = 0.8      # 内存压力 > 80% → LRU 停用

    # ── 核心方法 ──────────────────────────────────
    def register(self, skill_class, auto_activate=False, ..., default_config=None) -> str:
        """注册 Skill 类（不实例化，不占资源）"""

    def unregister(self, skill_id: str) -> bool:
        """注销 Skill（先停用再移除工厂）"""

    def activate(self, skill_id, corpus_callosum, hemispheres) -> bool:
        """激活 Skill（实例化+注册到脑区）"""

    def deactivate(self, skill_id: str) -> bool:
        """停用 Skill（释放资源）"""

    def execute(self, skill_id: str, input_data: Any) -> Any:
        """执行指定 Skill（自动更新 LRU）"""

    def execute_all(self, input_data, sorted_by_priority=True) -> Dict[str, Any]:
        """按优先级顺序执行所有已激活 Skill（链式流水线）"""
```

**关键设计点**：
1. **三层状态分离**：注册（不占资源）→ 激活（占资源）→ 执行（用资源），避免不必要的实例化。
2. **依赖注入**：通过 `default_config` 注入底层模块引用（如 `{"registry": registry}`），避免 Skill 与底层循环依赖。
3. **LRU 排序**：`_active_skills` 用 `OrderedDict`，`touch()` 更新访问位置，供 `forget_lru` 使用。
4. **失败记录**：每次激活失败都记 `_activation_failures[skill_id] = reason`，进入激活报告（用户硬约束）。

### 3.3 Hemisphere 多处理器扩展

**文件**：[hemisphere.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/corpus_callosum/hemisphere.py)

向后兼容地扩展为多处理器支持：

```python
class Hemisphere(BaseModule):
    def __init__(self, ...):
        # 现有（保留，向后兼容）
        self._processor: Optional[Callable] = None
        # 新增（多处理器，按 skill_id 索引）
        self._processors: Dict[str, Callable] = {}

    # 现有（保留，向后兼容）
    def set_processor(self, processor: Callable):
        self._processor = processor

    # 新增
    def register_processor(self, skill_id: str, processor: Callable):
        """注册技能处理器"""
        self._processors[skill_id] = processor

    def unregister_processor(self, skill_id: str):
        """注销技能处理器"""
        self._processors.pop(skill_id, None)

    def process(self, data: Any, skill_id: str = None):
        """处理数据（可指定技能，否则用默认处理器）"""
        if skill_id and skill_id in self._processors:
            return self._processors[skill_id](data)
        if self._processor:
            return self._processor(data)
        return data
```

**关键设计点**：保留原有 `_processor` 字段，新增 `_processors` 字典，向后兼容不破坏现有调用。

---

## 四、三类 Skill 设计

### 4.1 内置 Skill（基础工作流，随系统启动）

**目录**：[builtin/](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/)

| Skill ID | 名称 | 脑区 | 文件 | 来源 |
|---|---|---|---|---|
| `builder_reviewer` | 构建+审查工作流 | 左脑+右脑 | [builder_reviewer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/builder_reviewer.py) | 双脑体工作流方案 |
| `seed_injection` | 种子权重注入 | 左脑 | [seed_injection.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/seed_injection.py) | 预训练种子叠加方案 |
| `cognitive_gradient` | 认知梯度计算 | 左脑 | [cognitive_gradient.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/cognitive_gradient.py) | COGNITIVE_GRADIENT_FORMATION_CASE |
| `information_flow` | 信息流推理 | 左脑 | [information_flow.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/information_flow.py) | dynamic.py#run_information_flow |

**特征**：
- 处理器逻辑硬编码在 Skill 类中
- 随系统启动自动注册（`BUILTIN_SKILLS` 列表）
- 优先级高（PRIORITY < 50）
- 不可注销（系统基础能力）

### 4.2 学习型 Skill（训练产出，动态加载）

**目录**：[learned/](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/)

| 文件 | 作用 |
|---|---|
| [base.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/base.py) | `LearnedWorkflowSkill` 基类，包装 `DistilledSkill` 软标签数据 |
| [factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/factory.py) | `SkillFactory` 训练钩子，达阈值自动产出 Skill |
| [persistence.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/persistence.py) | `LearnedSkillStore` 持久化到 `data/skills/` |

**特征**：
- 处理器用软标签匹配（不是硬编码逻辑）
- 训练达阈值自动产出（`val_acc > 0.75` 或 `成熟度 > 0.8`）
- 可持久化到磁盘，重启后从 `data/skills/` 加载
- 优先级中等（PRIORITY 50-60）
- 可被遗忘机制停用/注销

### 4.3 组合 Skill（多 Skill 编排）

**目录**：[composite/](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/composite/)

| 文件 | 作用 |
|---|---|
| [base.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/composite/base.py) | `CompositeSkill` 基类 + `OrchestrationPlan` + `SkillSlot` |
| [loader.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/composite/loader.py) | `CompositeSkillLoader` 从 YAML 动态生成子类 |
| [composite_skills.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/composite_skills.yaml) | 组合 Skill 配置文件 |

**特征**：
- 无自己的处理器，编排子 Skill 执行
- 通过 YAML 配置定义（无需写代码）
- 优先级低（PRIORITY 60+）
- 三种协作模式（详见第六章）

---

## 五、动态加载/卸载流程

### 5.1 加载流程

```
Skill 加载流程:

Step 1: 注册（register）
  skill_class → WorkflowRegistry.register()
  → 存入 _skill_factories（延迟实例化，不占资源）
  → 记录到 _activation_log

Step 2: 激活（activate）
  WorkflowRegistry.activate(skill_id, cc, hemispheres)
  → 实例化 Skill（合并 default_config）
  → Skill.activate():
    - 检查 REQUIRED_HEMISPHERES 可用
    - 检查 REQUIRED_TRACTS 可用（用 list_tracts API）
    - 调用 _on_activate(cc, hemispheres)
      - 注册处理器到 Hemisphere.register_processor()
      - 注册数据流到 Tract.register_dataflow()
    - 标记 _activated = True
  → 存入 _active_skills（LRU 尾部）
  → 失败记 _activation_failures[skill_id] = reason

Step 3: 执行（execute）
  WorkflowRegistry.execute(skill_id, input_data)
  → Skill.execute(input_data)
    - 检查 _activated
    - 调用 _execute(input_data)
    - 更新 _execution_count / _success_count / _last_executed_at
  → 更新 LRU 位置（touch）
  → 返回结果
```

### 5.2 卸载流程

```
Skill 卸载流程:

Step 1: 停用（deactivate）
  WorkflowRegistry.deactivate(skill_id)
  → Skill.deactivate():
    - 调用 _on_deactivate()
      - 从 Hemisphere.unregister_processor() 注销
      - 从 Tract.unregister_dataflow() 注销
      - 释放 _resources 中的资源
    - 标记 _activated = False
  → 从 _active_skills 移除
  → 记录到 _activation_log

Step 2: 注销（unregister，可选）
  WorkflowRegistry.unregister(skill_id)
  → 先调 deactivate（如果还激活）
  → 从 _skill_factories 移除
  → 从 _skill_default_configs 移除
  → 从 _activation_failures 移除
  → 完全删除该 Skill
```

### 5.3 系统启动时的初始化

**文件**：[dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) 中的 `_init_workflow_registry` 方法

```python
def _init_workflow_registry(self, hemispheres):
    """初始化工作流注册表 — 脑区工作流动态扩展核心"""
    registry = WorkflowRegistry()

    # 1. 注册内置 Skill（基础工作流）
    for skill_class in BUILTIN_SKILLS:
        registry.register(
            skill_class,
            auto_activate=True,
            corpus_callosum=self._corpus_callosum,
            hemispheres=hemispheres,
            default_config={"assembler": self},
        )

    # 2. 加载持久化的学习型 Skill（训练产出）
    #    从 data/skills/ 加载已保存的 DistilledSkill
    #    （详见 SkillFactory 章节）

    # 3. 加载组合 Skill 配置（Phase 4）
    composite_count = registry.load_composites_from_yaml(
        auto_activate=True,
        corpus_callosum=self._corpus_callosum,
        hemispheres=hemispheres,
    )

    # 4. 保存到 self._workflow_registry
    self._workflow_registry = registry
```

**关键设计点**：
1. 内置 Skill 自动激活（系统基础能力）
2. 学习型 Skill 从磁盘加载（训练产出的持久化数据）
3. 组合 Skill 从 YAML 加载（配置驱动，无需写代码）
4. 每一类加载失败都优雅降级（记日志，不阻塞系统启动）

---

## 六、组合 Skill 编排（Phase 4）

### 6.1 三种协作模式

**文件**：[composite/base.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/composite/base.py)

```python
@dataclass
class OrchestrationPlan:
    """编排计划 — 定义组合 Skill 的执行策略"""
    collaboration_type: str = "pipeline_with_feedback"
    # 三种模式之一:
    #   pipeline_with_feedback: 链式流水线 + 回溯重试
    #   parallel_voting:        并行执行 + 投票聚合
    #   hierarchical:           按 role 分层级执行
    skill_slots: List[SkillSlot] = field(default_factory=list)
    confidence_threshold: float = 0.7   # pipeline 回溯阈值
    max_iterations: int = 3             # pipeline 最大回溯次数
    role_priorities: Dict[str, int] = field(default_factory=dict)

@dataclass
class SkillSlot:
    """子 Skill 槽位"""
    skill_id: str
    role: str = "default"               # hierarchical 模式用
    priority: int = 50                  # 接线优先级（硬约束）
    pass_input: bool = True             # pipeline 模式：上一输出→下一输入
    fallback_passthrough: bool = True   # 子 Skill 失败时是否透传输入
```

| 模式 | 执行方式 | 适用场景 | 示例 |
|---|---|---|---|
| `pipeline_with_feedback` | 链式流水线，置信度不足回溯重试 | 有明确前后依赖的工作流 | 种子注入→认知梯度→信息流 |
| `parallel_voting` | 并行执行同一输入，投票聚合 | 多模型/多视角决策 | 多感知模态融合 |
| `hierarchical` | 按 role 分层级执行（底层→高层） | 层级化认知处理 | 感知→特征提取→认知→推理→输出 |

### 6.2 YAML 配置驱动

**文件**：[composite_skills.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/composite_skills.yaml)

```yaml
version: "1.0.0"
description: "组合 Skill 编排注册表 — 将多个子 Skill 编排为复合工作流"

# 角色优先级（用于 hierarchical 模式，数字越小越底层）
role_priorities:
  input_processing: 0
  perception: 1
  feature_extraction: 1
  core_cognition: 2
  memory: 3
  reasoning: 4
  verification: 5
  output_generation: 6

composites:
  # ── 组合 Skill 1: 种子到信息流编排 ──────────────────
  # 链式流水线：种子注入 → 认知梯度计算 → 信息流推理
  seed_to_flow:
    name: "种子到信息流编排"
    collaboration_type: "pipeline_with_feedback"
    confidence_threshold: 0.7
    max_iterations: 2
    skill_slots:
      - skill_id: "seed_injection"
        role: "input_processing"
        priority: 10
        pass_input: true
        fallback_passthrough: true
      - skill_id: "cognitive_gradient"
        role: "core_cognition"
        priority: 20
        pass_input: true
        fallback_passthrough: true
      - skill_id: "information_flow"
        role: "output_generation"
        priority: 30
        pass_input: true
        fallback_passthrough: false

  # ── 组合 Skill 2: 构建并验证 ──────────────────
  build_and_verify:
    name: "构建并验证编排"
    collaboration_type: "hierarchical"
    skill_slots:
      - skill_id: "builder_reviewer"
        role: "core_cognition"
        priority: 10
      - skill_id: "cognitive_gradient"
        role: "verification"
        priority: 20

  # ── 组合 Skill 3: 并行感知决策 ──────────────────
  parallel_perceive_decide:
    name: "并行感知决策"
    collaboration_type: "parallel_voting"
    skill_slots:
      - skill_id: "information_flow"
        role: "perception"
        priority: 10
      - skill_id: "cognitive_gradient"
        role: "perception"
        priority: 10
```

### 6.3 动态子类生成

**文件**：[composite/loader.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/composite/loader.py)

`CompositeSkillLoader` 从 YAML 动态生成 `CompositeSkill` 子类：

```python
class CompositeSkillLoader:
    def build_class(self, composite_id: str) -> Optional[Type[CompositeSkill]]:
        """从 YAML 配置动态生成 CompositeSkill 子类"""
        spec = self._config.get("composites", {}).get(composite_id)
        if not spec:
            return None

        # 构造 OrchestrationPlan
        plan = OrchestrationPlan(
            collaboration_type=spec.get("collaboration_type", "pipeline_with_feedback"),
            skill_slots=[SkillSlot(**slot) for slot in spec.get("skill_slots", [])],
            confidence_threshold=spec.get("confidence_threshold", 0.7),
            max_iterations=spec.get("max_iterations", 3),
        )

        # 动态生成子类（避免污染基类）
        cls = type(
            f"CompositeSkill_{composite_id}",
            (CompositeSkill,),
            {
                "SKILL_ID": composite_id,
                "SKILL_NAME": spec.get("name", composite_id),
                "_default_plan": plan,
            },
        )
        return cls

    def register_all(self, registry, auto_activate=False, ...):
        """注册所有组合 Skill 到 Registry"""
        for composite_id in self._config.get("composites", {}):
            cls = self.build_class(composite_id)
            if cls:
                registry.register(cls, default_config={"registry": registry})
```

**关键设计点**：
1. **配置驱动**：新增组合 Skill 只改 YAML，不改代码。
2. **动态子类**：用 `type()` 动态生成子类，避免基类被污染。
3. **延迟激活**：注册时不激活，启动时统一激活（`auto_activate=True`）。
4. **优雅降级**：YAML 不存在或解析失败时记日志返回空配置，不阻塞系统。

---

## 七、学习型 Skill 产出机制（Phase 3）

### 7.1 SkillFactory 工作流

**文件**：[learned/factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/factory.py)

```
训练 epoch 结束
  → SkillFactory.on_epoch_end(epoch, train_loss, val_loss, val_acc)
  → 检测能力阈值:
      条件1: val_acc > 0.75 (DEFAULT_VAL_ACC_THRESHOLD)
      条件2: 概念成熟度 > 0.8 (DEFAULT_MATURATION_THRESHOLD)
      条件3: epoch >= 3 (DEFAULT_MIN_EPOCHS)
      条件4: 该概念未在冷却期 (DEFAULT_COOLDOWN_EPOCHS=5)
  → 调用 KnowledgeDistiller 蒸馏出 DistilledSkill 软标签数据
  → 实例化 LearnedWorkflowSkill 包装 DistilledSkill
  → 注册到 WorkflowRegistry
  → 持久化到 data/skills/
  → 新工作流上线，可执行
```

### 7.2 与训练管道的集成

**文件**：[pipeline_controller.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/pipeline_controller.py)

`TrainingPipelineController` 提供 `set_skill_factory()` 方法实现延迟注入：

```python
class TrainingPipelineController(ToolBase):
    def __init__(self, config=None):
        # 学习型 Skill 产出工厂（可选，脑区工作流动态扩展 Phase 3）
        self._skill_factory: Any = None

    def set_skill_factory(self, factory: Any) -> "TrainingPipelineController":
        """延迟注入 SkillFactory（解决循环依赖）"""
        self._skill_factory = factory
        return self
```

**关键设计点**：
1. **延迟注入**：`SkillFactory` 可能在控制器初始化后才创建，通过 setter 注入解决循环依赖。
2. **优雅降级**：`SkillFactory` 不可用时记日志跳过，不阻塞训练。
3. **不重造**：复用 `KnowledgeDistiller`（技能蒸馏）和 `ConceptMaturationTracker`（成熟度检测）。

### 7.3 持久化与重启加载

**文件**：[learned/persistence.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/persistence.py)

`LearnedSkillStore` 将训练产出的 `DistilledSkill` 序列化到 `data/skills/`：

```
data/skills/
  ├── perception_cognition_v1.json    # 感知→认知工作流 v1
  ├── memory_reflection_v1.json       # 记忆→反思工作流 v1
  └── tool_calling_v1.json            # 工具调用工作流 v1
```

系统重启时，`_init_workflow_registry` 会从 `data/skills/` 加载已保存的 Skill 并注册。

---

## 八、遗忘机制（资源管理）

### 8.1 四种遗忘策略

**文件**：[registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/registry.py)

| 策略 | 方法 | 触发条件 | 动作 |
|---|---|---|---|
| 长期未执行 | `forget_inactive()` | Skill 30 天未执行 | 停用（保留注册） |
| 低成功率 | `forget_low_success()` | 成功率 < 20% | 标记待优化（不停用） |
| LRU 内存压力 | `forget_lru()` | 内存压力 > 80% | LRU 停用最久未用的 |
| 组合 Skill 优化 | `optimize_composites()` | 子 Skill 成功率 < 30% | 标记低性能子 Skill |

### 8.2 统一遗忘周期

`run_forget_cycle()` 整合四种策略，提供统一入口：

```python
def run_forget_cycle(
    self,
    memory_pressure: Optional[float] = None,
    inactive_threshold_sec: Optional[float] = None,
    low_success_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """统一遗忘周期 — 整合三种遗忘策略 + 组合 Skill 优化

    应在系统空闲或定期调度时调用，执行完整的遗忘+优化流程：
      1. forget_inactive: 停用长时间未执行的 Skill
      2. forget_low_success: 标记成功率低的 Skill（供自优化）
      3. forget_lru: 内存压力时 LRU 停用
      4. optimize_composites: 标记组合 Skill 中的低性能子 Skill
    """
    report = {
        "timestamp": time.time(),
        "deactivated_inactive": [],
        "low_success_skills": [],
        "deactivated_lru": [],
        "composite_low_performers": {},
    }
    # 每一步都 try/except 优雅降级，记 debug 日志
    ...
    return report
```

**关键设计点**：
1. **统一入口**：一次调用完成所有遗忘+优化，避免分散调度。
2. **优雅降级**：每步独立 try/except，单步失败不影响其他步。
3. **报告产出**：返回结构化报告，供激活状态报告（用户硬约束）引用。

---

## 九、激活状态报告（用户硬约束合规）

### 9.1 get_activation_report()

```python
def get_activation_report(self) -> Dict[str, Any]:
    """获取激活状态报告

    合规: 用户硬约束 — 必须包含激活模块、失败模块、失败原因、调用统计
    """
    return {
        "registered_count": len(self._skill_factories),
        "active_count": len(self._active_skills),
        "failed_count": len(self._activation_failures),
        "active_skills": [skill.get_status() for skill in self._active_skills.values()],
        "failed_skills": [
            {"skill_id": sid, "failure_reason": reason, "registered": sid in self._skill_factories}
            for sid, reason in self._activation_failures.items()
        ],
        "call_statistics": {
            "total_executions": total_exec,
            "total_successes": total_success,
            "total_failures": total_failure,
            "overall_success_rate": ...,
        },
        "recent_events": self._activation_log[-20:],
    }
```

### 9.2 合规对照

| 用户硬约束 | 本机制合规性 |
|---|---|
| 动态激活模式 | ✅ Skill 按需 activate/deactivate |
| 优雅降级 | ✅ Skill 激活失败记日志+跳过，不崩溃 |
| 激活状态报告 | ✅ `get_activation_report()` 记录所有 Skill 状态 |
| 失败模块记日志+失败原因 | ✅ `_activation_failures` 记录失败原因 |
| 禁止硬编码 | ✅ 工作流作为 Skill 动态注册 |
| 不创建 *_bridge.py/*_adapter.py | ✅ 直接扩展 Hemisphere/Tract |
| 所有接线规则包含 priority | ✅ Skill 注册时声明 PRIORITY，按数字小先执行 |

---

## 十、关键代码引用

### 10.1 核心机制

| 组件 | 文件 | 作用 |
|---|---|---|
| WorkflowSkill 基类 | [skill_base.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/skill_base.py) | 所有脑区工作流的统一接口 |
| WorkflowRegistry | [registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/registry.py) | 动态管理所有脑区工作流 Skill |
| Hemisphere 多处理器 | [hemisphere.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/corpus_callosum/hemisphere.py) | 扩展支持按 skill_id 索引多处理器 |
| Tract 多数据流 | [tract.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/corpus_callosum/tract.py) | 扩展支持多数据流注册 |

### 10.2 内置 Skill（Phase 2）

| Skill | 文件 | 作用 |
|---|---|---|
| BuilderReviewerSkill | [builder_reviewer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/builder_reviewer.py) | 双脑体构建+审查工作流 |
| SeedInjectionSkill | [seed_injection.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/seed_injection.py) | 种子权重注入工作流 |
| CognitiveGradientSkill | [cognitive_gradient.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/cognitive_gradient.py) | 认知梯度计算工作流 |
| InformationFlowSkill | [information_flow.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/information_flow.py) | 信息流推理工作流 |
| BUILTIN_SKILLS 列表 | [__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/builtin/__init__.py) | 系统启动时注册的内置 Skill 列表 |

### 10.3 学习型 Skill（Phase 3）

| 组件 | 文件 | 作用 |
|---|---|---|
| LearnedWorkflowSkill | [learned/base.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/base.py) | 学习型 Skill 基类，包装 DistilledSkill |
| SkillFactory | [learned/factory.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/factory.py) | 训练钩子，达阈值自动产出 Skill |
| LearnedSkillStore | [learned/persistence.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/learned/persistence.py) | 持久化到 data/skills/ |
| TrainingPipelineController 钩子 | [pipeline_controller.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/pipeline_controller.py) | `set_skill_factory()` 延迟注入 |

### 10.4 组合 Skill（Phase 4）

| 组件 | 文件 | 作用 |
|---|---|---|
| CompositeSkill 基类 | [composite/base.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/composite/base.py) | 组合 Skill + OrchestrationPlan + SkillSlot |
| CompositeSkillLoader | [composite/loader.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/composite/loader.py) | 从 YAML 动态生成子类 |
| composite_skills.yaml | [composite_skills.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/composite_skills.yaml) | 组合 Skill 配置文件 |

### 10.5 系统集成

| 组件 | 文件 | 作用 |
|---|---|---|
| _init_workflow_registry | [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) | 启动时初始化工作流注册表 |
| WorkflowRegistry 包 | [__init__.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/modeling/workflow/__init__.py) | 模块导出 |

---

## 十一、与现有架构的集成关系

### 11.1 不重造清单

| 已有机制 | 复用方式 |
|---|---|
| SkillOrchestrator | 不重造，组合 Skill 用 CompositeSkill 替代静态编排 |
| SelfOptimizingWorkflowExecutor | 直接复用，优化已激活的 Skill |
| Hemisphere | 扩展 `register_processor`/`unregister_processor`，保留原 `set_processor` |
| Tract | 扩展 `register_dataflow`/`unregister_dataflow` |
| CorpusCallosum | 直接使用，作为 Skill 激活时的注入对象 |
| KnowledgeDistiller | 直接复用，SkillFactory 调用其蒸馏能力 |
| ConceptMaturationTracker | 直接复用，SkillFactory 调用其成熟度检测 |
| _activation_status | 直接使用，Skill 激活状态记录到此 |
| _record_activation_success/failure | 直接使用 |

### 11.2 正交关系

| 机制 | 关系 |
|---|---|
| 双脑体工作流方案 | `builder_reviewer` Skill 是该方案的封装 |
| 自组装能力补齐方案 | `seed_injection` Skill 调用自组装能力 |
| 冷启动审计与修复方案 | Skill 激活失败记录到激活报告 |
| 权重生命周期方案 | Skill 的训练产出权重由生命周期方案管理 |
| 时空分片加载方案 | 大型 Skill 的权重可走时空分片加载 |
| 认知梯度形成机制 | `cognitive_gradient` Skill 是该机制的封装 |

---

## 十二、与传统 AI 系统的根本差异

### 12.1 调用模型对比

```
传统 AI Agent 框架:
  User → LLM → 选择 Skill（工具）→ 调用外部函数 → 返回结果给 LLM → 生成回复
  ↑ Skill 是 LLM 的外部工具，无状态，每次重新调用

天道脑区工作流:
  Stimulus → 脑区 → Skill（已激活的工作流）→ Hemisphere 处理器 → 输出
  ↑ Skill 是脑体内的神经回路，有状态，持续运行
  ↑ LLM（语言中枢）只是脑区的一个组件，不是中央调度器
```

### 12.2 关键差异

| 维度 | 传统 AI Agent | 天道脑区工作流 |
|---|---|---|
| Skill 的本质 | LLM 的外部工具 | 脑体内的神经回路 |
| Skill 的调度 | LLM 决定调用哪个 | 脑区根据激活级别自动调度 |
| Skill 的状态 | 无状态 | 有状态（激活/停用/统计） |
| Skill 的学习 | 重新训练 LLM | 训练达阈值自动产出新 Skill |
| Skill 的组合 | Prompt 编排 | CompositeSkill 数据流编排 |
| Skill 的资源管理 | 无 | 遗忘机制（LRU + 低成功率） |
| Skill 的执行位置 | 外部进程/容器 | 脑区内的处理器 |
| 中央调度器 | LLM | 无中央调度器，脑区自主运行 |

### 12.3 哲学差异

**传统 AI**：LLM 是大脑，Skill 是手脚（工具）。
**天道**：脑区是大脑，Skill 是神经回路（功能模块），LLM 只是语言中枢（一个脑区）。

这解释了为什么天道的 Skill 不是"被调用"，而是"自己运行"——它不是工具，是脑体内部的功能模块。

---

## 十三、后续演进方向

### 13.1 已完成（Phase 1-4）

| Phase | 内容 | 状态 |
|---|---|---|
| Phase 1 | 核心机制（WorkflowSkill + WorkflowRegistry + Hemisphere/Tract 扩展） | ✅ 已完成 |
| Phase 2 | 内置 Skill 迁移（4 个基础工作流） | ✅ 已完成 |
| Phase 3 | 学习型 Skill 产出（SkillFactory + 持久化） | ✅ 已完成 |
| Phase 4 | 组合 Skill 编排（YAML 配置 + 三种协作模式） | ✅ 已完成 |

### 13.2 待演进

| 方向 | 内容 | 优先级 |
|---|---|---|
| Skill 间通信 | 子 Skill 通过纤维束交换中间结果（不只是数据流） | 中 |
| Skill 版本管理 | 同一 Skill 的多版本共存与切换 | 中 |
| Skill 可视化 | 前端展示已激活 Skill 的状态、执行统计 | 低 |
| Skill 自演化 | Skill 自身参数的微调（不重新训练全脑） | 低 |
| 跨脑区 Skill | 一个 Skill 同时使用多个脑区的处理器 | 低 |

---

## 十四、验证标准

| 验证项 | 标准 | 状态 |
|---|---|---|
| 动态注册 | `WorkflowRegistry.register()` 可注册新 Skill，不修改核心代码 | ✅ |
| 动态激活 | `activate()` 后 Skill 可执行，状态记录到激活报告 | ✅ |
| 动态卸载 | `deactivate()` 后资源释放，半球处理器注销 | ✅ |
| 向后兼容 | Hemisphere 原有 `set_processor`/`process` 不受影响 | ✅ |
| 内置 Skill 迁移 | 4 个内置 Skill 可作为 Skill 执行 | ✅ |
| 学习型 Skill 产出 | 训练达阈值后自动产出 Skill 并注册 | ✅ |
| 组合 Skill | 多个 Skill 可组合执行，数据流正确传递 | ✅ |
| 遗忘机制 | LRU 停用 + 低成功率标记可执行 | ✅ |
| 激活报告 | Skill 激活状态记录到 `_activation_status` | ✅ |
| YAML 配置驱动 | 新增组合 Skill 只改 YAML，不改代码 | ✅ |

---

## 十五、结论

### 15.1 核心成果

1. **工作流即 Skill**：脑区工作流从"硬编码函数调用链"升级为"可插拔 Skill 模块"。
2. **三类 Skill 完整**：内置（基础）+ 学习型（训练产出）+ 组合（编排）形成完整生态。
3. **动态加载/卸载**：注册→激活→执行→停用→注销，全生命周期管理。
4. **遗忘机制**：LRU + 低成功率 + 长期未执行 + 组合优化，资源自动回收。
5. **配置驱动组合**：YAML 定义组合 Skill，无需写代码。
6. **训练集成**：训练达阈值自动产出新 Skill，实现"学习新技能"。

### 15.2 与人脑的对应达成

| 人脑机制 | 天道实现 | 验证 |
|---|---|---|
| 学习新技能不改变脑区结构 | 注册新 Skill 不改核心代码 | ✅ |
| 技能熟练度提升 | Skill 执行统计 + 自优化 | ✅ |
| 遗忘不常用技能 | 遗忘机制（30 天未执行→停用） | ✅ |
| 技能组合 | CompositeSkill 编排 | ✅ |
| 技能间数据传递 | 纤维束 + 数据流 | ✅ |

### 15.3 哲学意义

本机制实现了"脑区工作流即插拔"的设计理念，使天道系统具备了**通过学习扩展能力**的基础——不再需要修改核心代码来新增工作流，而是通过注册新 Skill 来"学习新技能"。这与项目核心定位（意识承载与上传）一致：意识不是硬编码的逻辑，而是动态学习形成的技能网络。
