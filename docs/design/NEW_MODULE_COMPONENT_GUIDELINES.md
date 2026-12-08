# 新建模块/组件/系统规范 — 判断流程与检查清单

> **文档版本**: v1.0.0
> **创建日期**: 2026-07-15
> **状态**: 🟢 生效中
> **适用范围**: 所有新建模块、组件、系统、算法接入、第三方集成
> **执行要求**: ⚠️ **每次执行新建类任务前必须阅读本文档**
>
> **关联文档**:
> - [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) — 金字塔沉积架构总纲
> - [WIRING_PYRAMID_ALIGNMENT.md](WIRING_PYRAMID_ALIGNMENT.md) — 接线与金字塔对齐规范
> - [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) — 连接治理与接线图
> - [DIRECTORY_DESIGN.md](DIRECTORY_DESIGN.md) — 目录结构设计规范
> - [WIRING_COMPOSITION_AND_SINKING.md](WIRING_COMPOSITION_AND_SINKING.md) — 接线组合与下沉声明
> - [spec_01_naming_normalization.md](spec_01_naming_normalization.md) — 命名规范
> - 权威配置: `configs/model/wiring/wiring_groups.yaml`
> - 检测工具: `scripts/detect_wiring_conflicts.py`

---

> **一句话准则**：先判断"它是什么"，再判断"放哪层"，最后用配置接线，不要写连接文件。

---

## 零、为什么要有这份规范

### 0.1 历史教训

项目最严重的问题不是缺少算法，而是**连接泛滥**：

| 指标 | 数值 | 说明 |
|------|:----:|------|
| 文件名含 bridge/adapter/integration 等连接词 | 210+ | 占全仓 7.1% |
| 类名是连接型(*Bridge/*Adapter/*Integrator) | 303 | 占 6.9% |
| 同名类（多处定义） | 610 | 概念变体爆炸 |
| 概念变体 / 异名同实族 | 200+ / 15+ | 重复造轮子 |

**核心洞察**：每需要连一次就硬编码 import + 新建一个文件，这才是重复文件爆炸的根源。

### 0.2 本文档解决什么

1. **拿到一个新想法/第三方项目，先判断它属于什么**
2. **判断应该下沉到金字塔哪一层，还是上升成系统**
3. **用声明式接线替代硬编码连接文件**
4. **提供可执行的检查清单，避免遗漏**

---

## 一、先分清：它是什么？

### 1.1 五个核心概念

| 概念 | 定义 | 本质 | 典型特征 |
|------|------|------|---------|
| **算法** | 单一计算方法/数学公式 | 怎么算 | 纯函数、无状态、输入→输出 |
| **组件** | 封装好的可复用功能单元 | 做什么 | 有接口、可替换、单一职责 |
| **模块** | 横向算子（不属于纵向层级） | 怎么连 | encode/fuse/invoke 等连接算子 |
| **系统** | 独立业务边界，有自己的入口出口 | 做业务 | 有输入输出边界、独立生命周期 |
| **模型** | 由组件配置组装出的认知体 | 怎么拼 | 不造零件，只搭积木 |

### 1.2 判断流程图

```
拿到一个新东西
    │
    ├─ 是纯数学/纯计算？ ── 是 ──▶ 算法（L2/L4）
    │
    ├─ 是封装好的功能单元？ ── 是 ──▶ 组件（L4 models）
    │
    ├─ 是连接/编排/调度逻辑？ ── 是 ──▶ 模块算子 / 接线配置
    │
    ├─ 有独立业务边界和入口？ ── 是 ──▶ 系统（L6 systems）
    │
    └─ 是把零件拼起来的图纸？ ── 是 ──▶ 模型配置（whole_brain/）
```

### 1.3 常见误判

| 常见错误 | 为什么错 | 正确做法 |
|---------|---------|---------|
| 把算法叫"模型" | 算法是零件，模型是组装好的成品 | 算法放 common/，组装图放 whole_brain/ |
| 把组件叫"系统" | 组件没有独立业务边界 | 组件放 L4，系统放 L6 |
| 每次连两个组件就新建 Bridge | Bridge 是硬编码接线 | 用 wiring_groups.yaml 声明 |
| 把工具函数放业务层 | 工具应该越通用越往下沉 | 下沉到 L2 tools/ |

---

## 二、再判断：放哪一层？（金字塔七层）

### 2.1 七层定义

```
L6 业务层        systems/[C4系统]/         ← 独立业务系统
  ↑
L5 应用层        common/L5_*/              ← 核心编排、服务接口
  ↑
L4 模块层        common/L4_0_engines/      ← 引擎实现
                 common/L4_1_models/      ← 模型组件
  ↑
L3 基类层        common/L3_0_base/         ← 抽象基类 / Mixin
  ↑
L2 工具层        common/L2_0_tools/        ← 工具函数 / 通用算子
  ↑
L1 定义层        common/L1_0_definitions/  ← 类型 / 常量 / 枚举
  ↑
L0 外部依赖      pip 包                    ← numpy/torch/yaml
```

### 2.2 下沉判断（往下走 = 更通用）

**满足以下任意一条 → 应该下沉**：

| 判断维度 | 下沉条件 | 判断问题 | 例子 |
|---------|---------|---------|------|
| **通用性** | 两个及以上上层模块会用到 | "别的地方会不会也用这个？" | 注意力机制 → L2 |
| **无状态** | 不依赖特定业务上下文 | "给输入就能出结果吗？" | 数学计算 → L2 |
| **纯算法** | 只有输入输出，没有副作用 | "除了计算还做别的吗？" | STDP规则 → L2/L3 |
| **类型定义** | 只定义数据结构，不含逻辑 | "这里面有执行逻辑吗？" | SensorFrame → L1 |
| **可抽象** | 有多个变体，可提炼基类 | "有没有类似的东西可以抽共性？" | 各种Encoder → BaseEncoder(L3) |

### 2.3 上升判断（往上走 = 更业务化）

**满足以下任意一条 → 应该上升**：

| 判断维度 | 上升条件 | 判断问题 | 例子 |
|---------|---------|---------|------|
| **业务绑定** | 只服务于特定业务场景 | "换个业务还能用吗？" | 天网视觉巡检 → L6 |
| **编排协调** | 调度多个组件协同工作 | "它是在指挥别人干活吗？" | 训练编排器 → L5 |
| **有状态** | 维护全局状态/生命周期 | "它管着资源/线程/状态吗？" | 训练引擎 → L4 |
| **对外接口** | 提供 API/服务入口 | "外面的系统要通过它进来吗？" | REST API → L5 |
| **配置组装** | 把零件拼成具体认知体 | "它是在搭积木吗？" | 全脑装配 → whole_brain |

### 2.4 层级速查表

| 它是什么 | 典型特征 | 放哪里 | 对应分组维度 |
|---------|---------|--------|------------|
| 类型/常量/枚举 | 只有数据定义，无执行逻辑 | L1 `definitions/` | definition_groups |
| 工具函数 | 纯函数、无状态、通用 | L2 `tools/` | tool_groups |
| 基类/接口/协议 | 抽象类、Mixin | L3 `base/` | class_groups |
| 算法实现 | 具体计算逻辑 | L4 `engines/` 或 `models/` | algorithm_groups |
| 功能组件 | 封装好的可复用单元 | L4 `models/` | component_groups |
| 业务能力/服务 | 组合组件完成功能 | L5 `services/` | functional_groups / service_groups |
| 独立系统 | 有自己的输入输出边界 | L6 `systems/` | system_groups |

### 2.5 依赖方向铁律

```
✅ 正确：上层 → 下层（调用更通用的东西）
✅ 正确：同层 → 同层（需声明 natural）
❌ 错误：下层 → 上层（反向依赖，必须整治）
```

**检测方法**：看 import 语句的方向。如果 `L2/tools/` 里 import 了 `L5/services/` 的东西，就是反向依赖。

---

## 三、第三方算法/项目接入流程

### 3.1 第一步：分类判断

```
                    ┌─────────────────────┐
                    │  这是什么类型的东西？ │
                    └──────────┬──────────┘
                               │
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                  ▼
       是算法/模型           是服务/接口        是完整应用
       （计算能力）         （外部功能）        （独立业务）
            │                  │                  │
            ▼                  ▼                  ▼
    接入全脑模型         适配器模式          作为C4子系统
  （拆零件沉到common）   （包一层Adapter）  （放 systems/xxx/）
```

### 3.2 第二步：如果是算法/模型 → 拆解下沉

**原则：不要整个搬进来，要拆成零件再用**

```
第三方项目
    │
    ├─ 提取通用算法 ──▶ 下沉到 common/L2_0_tools/ 或 L4_0_engines/
    │
    ├─ 提取可复用组件 ──▶ 下沉到 common/L4_1_models/
    │
    └─ 业务/配置部分 ──▶ 保留在 whole_brain/ 或 systems/ 作为组装逻辑
```

**为什么要拆？**
- 不拆的话 = 把别人的架构焊死在我们的架构里
- 拆成零件 = 我们可以灵活组装，多个模型可以复用同一个零件

### 3.3 第三步：接入方式选择

| 接入方式 | 适用场景 | 怎么做 |
|---------|---------|--------|
| **声明式接线** | 组件之间的连接 | 在 `wiring_groups.yaml` 加规则，不写代码 |
| **适配器模式** | 外部服务/API | 包一层 Adapter 统一接口，放 L5 services |
| **策略模式** | 多种实现可选 | 定义接口，多种策略，运行时切换 |
| **组合组** | 多个组件打包成能力单元 | 在 `composition_groups` 里声明组合 |

### 3.4 AutoDiscoverVariantFactory 模式：新算法怎么搭进共享层

> 这是"策略模式"在本项目的标准实现——新增算法不用改任何现有代码，只要放对目录、命名规范，工厂自动发现。

#### 3.4.1 适用场景

**意识/认知类组件**：代谢、感受质、觉醒、GWT 广播、意识指标计算等——这些算法逻辑放在 `common/L4_0_engines/cognitive/consciousness/variants/` 目录下。

#### 3.4.2 三步搭新算法

**第一步：写一个新文件**

放在 `src/common/L4_0_engines/cognitive/consciousness/variants/` 下：

```
variants/
├── metabolism.py          ← 现有：代谢耦合器
├── qualia_memory.py       ← 现有：感受质记忆
└── my_new_algorithm.py    ← 你要加的新算法
```

**第二步：定义一个类，类名和文件名对应（驼峰命名）**

```python
# variants/my_new_algorithm.py
class MyNewAlgorithm:
    def __init__(self, ...):
        ...
    def tick(self, state):
        ...
```

命名规范：`my_new_algorithm.py` → 类名 `MyNewAlgorithm`（下划线 → 驼峰）

**第三步：工厂自动发现，不需要手动注册**

`AutoDiscoverVariantFactory` 启动时自动扫描 `variants/` 目录：
- 遍历每个 .py 文件
- 找到文件名对应的驼峰类名
- 自动注册到工厂

**不需要在任何配置文件里手动声明**——这就是"零代码修改"。

#### 3.4.3 调用方式

```python
# ✅ 正确：通过工厂创建
from common.L4_0_engines.cognitive.consciousness import create_consciousness_component

my_algo = create_consciousness_component("my_new_algorithm")
my_algo.tick(state)
```

```python
# ❌ 禁止：直接 import 具体类（硬编码变体选择）
from ...variants.my_new_algorithm import MyNewAlgorithm
```

#### 3.4.4 在装配层（dynamic.py）怎么用

```python
# dynamic.py 里
self._my_algo = create_consciousness_component("my_new_algorithm")

def _update_my_algo(self, state):
    return self._my_algo.tick(state)
```

#### 3.4.5 核心原则

| 原则 | 说明 |
|------|------|
| **新组件只加文件，不改现有代码** | 放对目录 + 命名规范 = 自动注册 |
| **业务代码只通过工厂调用** | 不 import 具体实现类 |
| **算法逻辑在共享层维护** | 不在装配层硬编码（P35 已验证：下沉后零硬编码） |
| **配置驱动装配** | 新算法不用改 dynamic.py，只要加 variants/ 文件 |

#### 3.4.6 实际案例（P35 下沉成果）

dynamic.py 原来 5000+ 行硬编码算法，现已全部下沉为 12 个 variants：

| 共享层组件（variants/） | 原 dynamic.py 硬编码方法 |
|------------------------|------------------------|
| metabolism.py | _update_metabolism |
| qualia_memory.py | _update_qualia_memory |
| awakening_engine.py | _update_awakening_state |
| gwt_awakening_engine.py | _gwt_broadcast |
| consciousness_sync_engine.py | _compute_consciousness_metrics |
| ... | ... |

现在 dynamic.py 只剩 609 行纯编排层，全部委托调用。

### 3.5 绝对禁止


❌ **禁止新建以下类型的硬编码连接文件**：
- `*Bridge.py`
- `*Adapter.py`
- `*Integration.py`
- `*Fusion.py`
- `*Router.py`
- `*Pipeline.py`（除非是真正的数据流水线引擎）

**替代方案**：用 `wiring_groups.yaml` 的接线规则 + 通用算子（encode/fuse/invoke/invoke_chain）代替。

---

## 四、新建组件完整检查清单

> ⚠️ 每次新建组件/模块/系统时，逐项检查，全部通过才能提交。

### 4.1 层级与定位检查

- [ ] **概念定位正确**：明确是算法/组件/模块/系统/模型中的哪一种
- [ ] **层级判断正确**：按照第二章的判断标准，确认放在正确的 L1~L6 层
- [ ] **没有越界**：L4 不包含 L5 才有的业务逻辑，L2 不包含 L4 才有的状态
- [ ] **依赖方向正确**：只向下依赖（import 的都是更底层的东西），没有反向依赖
- [ ] **同层不互依**：同层模块之间没有直接互相 import，除非配置中显式声明

### 4.2 目录与命名检查

- [ ] **路径深度合规**：`src/common/` 下不超过 4 层深度
- [ ] **目录位置正确**：放在对应层级的对应功能目录下
- [ ] **命名规范**：
  - 类名：大驼峰（UpperCamelCase）
  - 文件名：蛇形（snake_case）
  - 常量：全大写下划线分隔
  - 私有成员：单下划线前缀
- [ ] **名字说明用途**：看到名字就知道它是干什么的、属于哪一层

### 4.3 接线声明检查

- [ ] **已加入 wiring_groups.yaml**：在对应分组中声明，或新增 bootstrap 接线规则
- [ ] **priority 明确**：数值越小越先执行，不与其他规则冲突
- [ ] **pyramid_direction 声明**：down / same / up，up 要说明理由
- [ ] **target_attr 正确**：挂载到 orchestrator 的正确属性上
- [ ] **init_args 合理**：所有参数可配置，没有硬编码的魔法数字
- [ ] **post_init 必要时使用**：初始化后需要绑定其他组件的，用 post_init，不要在 `__init__` 里硬找

### 4.4 质量与可维护性检查

- [ ] **单一职责**：一个组件只做一件事，做好一件事
- [ ] **可替换性**：同类型的组件可以互相替换，接口一致
- [ ] **无硬编码连接**：不直接 import 其他业务组件，通过配置/接口注入
- [ ] **有默认配置**：可以不传参数就跑起来（默认值合理）
- [ ] **错误降级**：依赖的硬件/服务不可用时，能优雅降级而不是崩溃

### 4.5 验证检查

- [ ] **dry-run 通过**：`BootstrapWiringAdapter.wire_all(dry_run=True)` 成功
- [ ] **实实例化通过**：`wire_all(dry_run=False)` 成功实例化
- [ ] **冲突检测通过**：`scripts/detect_wiring_conflicts.py` 无新冲突
- [ ] **基本功能验证**：核心功能至少跑通一次最小用例

---

## 五、金字塔下沉操作指南

### 5.1 什么时候该下沉

| 信号 | 说明 |
|------|------|
| 两个地方复制了同一段代码 | 应该下沉成共享工具 |
| 一个组件被多个上层模块 import | 应该下沉到更通用的层 |
| 一个类只有具体实现没有抽象基类 | 应该提炼基类下沉到 L3 |
| 一个模块里混着类型定义和实现 | 类型定义下沉到 L1 |

### 5.2 下沉操作四步法

1. **识别**：找到可下沉的部件，确认它的通用性
2. **移动**：把代码移到目标层的对应目录
3. **更新引用**：所有 import 路径更新为新路径
4. **登记**：在 `wiring_groups.yaml` 的 `sinking_declarations` 中登记

### 5.3 下沉声明格式

在 `wiring_groups.yaml` 的 `sinking_declarations` 中：

```yaml
sinking_declarations:
  <部件名>:
    source: <原路径>
    target: <目标路径>
    status: completed        # completed / pending / skipped
    reason: <为什么下沉/为什么跳过>
    sank_at: <日期>
```

---

## 六、常见反模式与纠正

### 反模式 1：硬编码接线桥接

```python
# ❌ 错误：新建一个 Bridge 文件硬连两个组件
class FooBarBridge:
    def __init__(self):
        self.foo = FooModule()   # 硬编码 import + 实例化
        self.bar = BarModule()   # 硬编码依赖
```

**纠正**：在 `wiring_groups.yaml` 中声明接线规则，由 `BootstrapWiringAdapter` 统一初始化和注入。

### 反模式 2：反向依赖

```python
# ❌ 错误：L2 工具 import L5 服务
# 文件: common/L2_0_tools/utils/helper.py
from common.L5_2_services.xxx import XxxService  # 反向依赖！
```

**纠正**：把需要的逻辑下沉，或者通过依赖注入（参数传入）而不是直接 import。

### 反模式 3：大而全的组件

```python
# ❌ 错误：一个组件做了 N 件事，无法复用
class SuperDuperManager:
    def load_config(self): ...      # 配置加载
    def train(self): ...             # 训练
    def infer(self): ...             # 推理
    def save_weights(self): ...      # 权重管理
    def send_notification(self): ... # 通知
```

**纠正**：拆成多个单一职责的组件，通过接线配置编排。

### 反模式 4：在模型层写算法

```
# ❌ 错误：whole_brain/ 里有大量算法实现
whole_brain/core/some_algorithm.py  ← 这里应该只有组装，不该有算法
```

**纠正**：算法实现下沉到 `common/L4_0_engines/` 或 `common/L2_0_tools/`，`whole_brain/` 只保留组装配置和装配逻辑。

---

## 七、快速决策参考卡

### 7.1 "这个新想法应该放哪？"

```
它是纯计算吗？ ──是──▶ L2 tools 或 L4 engines
    │
    否
    │
它是封装好的功能吗？ ──是──▶ L4 models
    │
    否
    │
它是业务流程吗？ ──是──▶ L5 services
    │
    否
    │
它是独立产品吗？ ──是──▶ L6 systems
    │
    否
    │
它只是数据结构吗？ ──是──▶ L1 definitions
```

### 7.2 "需要新建连接文件吗？"

```
两个组件需要连起来
    │
    ├─ 是一次性业务逻辑？ ──是──▶ 在对应业务层写
    │
    └─ 是通用连接模式？ ──是──▶ 加到 wiring_groups.yaml
                                   （不要新建 bridge/adapter 文件）
```

### 7.3 "该下沉还是上升？"

| 问题 | 是 → 下沉 | 是 → 上升 |
|------|----------|----------|
| 多个地方会用到它吗？ | ✅ | ❌ |
| 它依赖特定业务吗？ | ❌ | ✅ |
| 它有状态/管资源吗？ | ❌ | ✅ |
| 它是纯输入输出吗？ | ✅ | ❌ |
| 换个项目还能用吗？ | ✅ | ❌ |

---

## 八、相关文件与工具速查

| 用途 | 位置 |
|------|------|
| **接线配置** | `configs/model/wiring/wiring_groups.yaml` |
| **接线加载器** | `src/common/L2_0_tools/connectors/group_loader.py` |
| **接线适配器** | `src/common/L2_0_tools/connectors/bootstrap_adapter.py` |
| **冲突检测** | `scripts/detect_wiring_conflicts.py` |
| **金字塔总纲** | [PYRAMID_DEPOSITION_ARCHITECTURE.md](PYRAMID_DEPOSITION_ARCHITECTURE.md) |
| **接线-金字塔对齐** | [WIRING_PYRAMID_ALIGNMENT.md](WIRING_PYRAMID_ALIGNMENT.md) |
| **连接治理** | [CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md](CONNECTION_GOVERNANCE_AND_WIRING_GRAPH.md) |
| **目录规范** | [DIRECTORY_DESIGN.md](DIRECTORY_DESIGN.md) |
| **命名规范** | [spec_01_naming_normalization.md](spec_01_naming_normalization.md) |

---

## 九、版本记录

| 版本 | 日期 | 更新内容 |
|------|------|---------|
| v1.0.0 | 2026-07-15 | 初始版本，整合金字塔沉积、接线治理、目录规范中的新建相关内容，形成统一判断流程与检查清单 |

---

> **最后提醒**：拿不准的时候，宁肯下沉也不要上升。通用的东西放在越底层，越容易被复用，架构越健康。

---

## 七、P145 独立模块与训练孤岛禁止规范（2026-08-30 新增）

> **执行要求**: ⚠️ **每次新建模块/组件/训练器前必须阅读本节**
> **关联文档**: [P145_独立模块与训练孤岛根治方案.md](../validation/P145_独立模块与训练孤岛根治方案.md)
> **检测工具**: `scripts/architecture_audit.py`

### 7.1 四条架构铁律

| 铁律 | 内容 | 违反后果 |
|------|------|---------|
| **铁律1** | 新功能必须通过核心扩展点接入，禁止创建独立模块 | 架构审查工具告警 |
| **铁律2** | 禁止创建独立训练器，所有训练必须通过WholeBrainTrainingEngine | assert_no_standalone_trainer报错 |
| **铁律3** | 禁止独立验证脚本，验证必须通过核心测试框架 | 架构审查工具告警 |
| **铁律4** | 禁止补丁脚本，核心代码修改必须通过Edit工具直接修改 | 架构审查工具告警 |

### 7.2 核心扩展点清单

新建功能时，必须通过以下扩展点接入，禁止创建独立模块：

| 功能类型 | 核心扩展点 | 接入方式 |
|---------|-----------|---------|
| 硬件扫描 | `scan_hardware()` | 实现`_probe_*`函数，在scan_hardware中调用 |
| 训练组件 | `WholeBrainTrainingEngine` | 实现`TrainableComponent`接口，注册到`ComponentRegistry` |
| 服务/通讯 | `IntegrationOrchestrator` | 实现服务接口，通过`register_service()`注册 |
| 模型组件 | `module_registry` | 在`configs/model/module_registry/`中添加注册配置 |
| OS抽象 | `OSAbstractionLayer` | 实现平台接口，通过`register_platform()`注册 |

### 7.3 TrainableComponent统一训练接口

**所有可训练组件必须实现此接口，禁止自带独立Trainer。**

`python
from common.L3_0_base.base.trainer.trainable_component import (
    BaseTrainableComponent, TrainStepResult, ComponentTrainConfig,
)

class LanguageArea(BaseTrainableComponent):
    def get_component_name(self) -> str:
        return "language_area"

    def train_step(self, batch: Dict, global_step: int) -> TrainStepResult:
        logits = self.forward(batch["input_ids"])
        loss = self.criterion(logits, batch["labels"])
        return TrainStepResult(
            loss=loss,
            metrics={"loss": loss.item()},
        )

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="language_area",
            learning_rate=1e-4,
            weight_decay=1e-5,
        )
`

**组件只负责：**
- `get_trainable_params()`: 返回可训练参数
- `train_step()`: 执行单步前向计算，返回loss和metrics
- `get_component_name()`: 返回组件名称

**组件不负责：**
- ❌ 优化器创建（由WholeBrainTrainingEngine统一管理）
- ❌ 学习率调度（由统一调度器管理）
- ❌ 梯度裁剪（由引擎统一执行）
- ❌ 训练循环（由引擎统一调度）
- ❌ 检查点保存（由引擎统一管理）

### 7.4 架构审查工具使用

**每次优化完成后必须运行：**

`ash
python scripts/architecture_audit.py
`

**检测规则：**

| 规则ID | 检测内容 | 严重级别 |
|--------|---------|---------|
| REG-001 | 未注册到module_registry的模块 | WARNING |
| TRAIN-001 | 独立训练类（未接入WholeBrainTrainingEngine） | WARNING |
| SCRIPT-001 | 独立验证脚本（P*_verify*.py） | INFO |
| SCRIPT-002 | 补丁脚本（P*_patch*.py） | WARNING |
| BACKUP-001 | 备份目录中的训练类 | INFO |
| MODULE-001 | 新增模块目录（需确认是否已注册） | WARNING |

**通过标准：** 无新增WARNING级别问题。

### 7.5 训练孤岛禁止清单

以下行为属于训练孤岛，严格禁止：

| 禁止行为 | 正确做法 |
|---------|---------|
| 组件内创建自己的Trainer类 | 实现TrainableComponent接口 |
| 组件内创建自己的优化器 | 由WholeBrainTrainingEngine统一管理 |
| 组件内实现训练循环 | 由引擎统一调度train_step |
| 独立脚本训练某个组件 | 通过引擎的train_component_step |
| 训练结果不回流到全脑模型 | 引擎自动更新全脑权重 |
| 多个训练引擎并存 | 只使用WholeBrainTrainingEngine |

### 7.6 新功能开发流程（P145修订）

`
1. 分析核心扩展点，确定接入方式
   ↓
2. 通过扩展点实现功能（禁止创建独立模块）
   ↓
3. 注册到module_registry / ComponentRegistry
   ↓
4. 训练组件实现TrainableComponent接口
   ↓
5. 验证通过核心测试框架（禁止独立验证脚本）
   ↓
6. 运行架构审查工具 scripts/architecture_audit.py
   ↓
7. 确认无新增WARNING问题
   ↓
8. 结果回流到专项文档
`

### 7.7 存量治理计划

现有138个训练类、106个训练孤岛，按以下优先级治理：

| 优先级 | 治理对象 | 目标 |
|--------|---------|------|
| P0 | L4_0_engines下的训练类 | 迁移到WholeBrainTrainingEngine |
| P1 | L4_1_models下组件自带的trainer | 改造为TrainableComponent |
| P2 | L2_0_tools/training下的通用训练工具 | 下沉为引擎内部工具 |
| P3 | 备份目录中的训练类 | 清理或确认已迁移 |

**治理完成标准：** 训练类数量从138个收敛到核心5个以内（WholeBrainTrainingEngine + 4个基础工具）。
