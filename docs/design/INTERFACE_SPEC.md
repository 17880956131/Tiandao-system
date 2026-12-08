# 天道系统统一接口规范文档 (Interface Specification)

> **版本**: v1.0.0
> **生效日期**: 2026-06-21
> **关联**: [configs/interface_registry.yaml](../configs/interface_registry.yaml) |
> [src\common\L5_2_services\loader\interface_registry.py](../src\common\L5_2_services\loader\interface_registry.py) |
> [project_rules.md](../.trae/rules/project_rules.md#规则-28统一接口规范)

---

## 一、问题背景

历史上项目中有大量接口命名不一致的问题：

| 问题类型 | 示例 |
|---------|------|
| 同功能不同名 | `bootstrap` / `boot` / `init` |
| 同查询多接口 | `get_state()` / `health()` / `get_status()` / `report()` / `get_stats()` |
| 同持久化多接口 | `save_checkpoint()` / `backup()` |
| 同销毁多接口 | `shutdown()` / `stop()` / `cleanup()` |
| 无版本管理 | 接口无法追踪演进历史 |
| 无分类体系 | 所有接口混在一起 |

### 解决方案

> **不修改历史代码**，通过以下方式解决：
> 1. 定义**规范接口名**（canonical names）作为唯一标准
> 2. 声明**历史别名**（aliases）映射到规范名
> 3. 通过 `interface_registry.yaml` 配置文件统一管理
> 4. 通过 `InterfaceRegistry` 类统一读取和验证
> 5. 未来新接口**强制使用规范名**

---

## 二、接口分类体系

所有接口按**模块类别**分为 5 大类：

| 类别 | 说明 | 归属模块 |
|------|------|---------|
| `orchestrator` | 训练编排器 — 主导训练流程 | SelfEvolvingOrchestrator, UnifiedTrainingSystem, TiandaoSystem |
| `consciousness` | 意识空间 — Hilbert 空间、桥接、探索 | HilbertConsciousnessSpace, TrainableConsciousnessBridge, CuriosityEngine, DreamTimeModel |
| `sensor` | 传感器 — 物理信号采集 | EnvironmentSensor |
| `projector` | 投影器 — 概念/场态建模 | ConceptProjector, FieldEnergyModel |
| `system` | 系统级 — 辅助系统 | SelfOrganizingSystem, HardwareProfile, TrainingLogReplay |

---

## 三、规范接口名（Canonical Names）

所有新接口必须使用以下规范名，不得自创：

### 3.1 生命周期接口（所有模块必须实现）

| 规范名 | 说明 | 参数 | 返回 | 历史别名 |
|--------|------|------|------|---------|
| `init` | 初始化/引导 | `**kwargs` | `dict` | `bootstrap`, `boot`, `setup` |
| `query` | 查询状态 | `verbose=False` | `dict` | `get_state`, `health`, `get_status`, `report`, `get_stats`, `summary` |
| `persist` | 持久化 | `path=None` | `bool` | `save_checkpoint`, `backup`, `save` |
| `load` | 加载恢复 | `path=None` | `bool` | `restore`, `load_checkpoint` |
| `destroy` | 销毁/关闭 | — | — | `shutdown`, `stop`, `cleanup`, `close` |

### 3.2 训练相关接口

| 规范名 | 说明 | 参数 | 返回 |
|--------|------|------|------|
| `train_step` | 单步训练 | `text=str`, `**kwargs` | `dict`（含 loss） |
| `auto_train` | 自动循环训练 | `interval_s=float` | — |
| `stop_train` | 停止自动训练 | — | — |
| `is_learning` | 是否正在学习 | — | `bool` |

### 3.3 意识空间接口

| 规范名 | 说明 | 参数 | 返回 |
|--------|------|------|------|
| `evolve` | 演化意识空间 | `dt=float` | `None` |
| `encode` | 编码概念 | `name=str`, `**kwargs` | `np.ndarray` |
| `superpose` | 叠加态编码 | `weights=dict` | `np.ndarray` |
| `measure` | 测量可观测量 | `observable=str` | `tuple` |
| `born_probs` | Born 概率分布 | — | `dict` |
| `coherence` | 相干性度量 | — | `float` |
| `entropy` | 熵度量 | — | `float` |
| `purity` | 纯度度量 | — | `float` |
| `snapshot` | 获取状态快照 | — | `dict` |

### 3.4 传感器接口

| 规范名 | 说明 | 参数 | 返回 |
|--------|------|------|------|
| `sense` | 感知物理信号 | `hint=''` | `dict` |
| `cleanup` | 清理传感器 | — | — |

### 3.5 投影器接口

| 规范名 | 说明 | 参数 | 返回 |
|--------|------|------|------|
| `project` | 投影到世界模型 | `concept=str`, `**kwargs` | `dict` |
| `analyze` | 分析场态能量 | `hilbert=obj` | `dict` |
| `describe` | 描述投影结果 | `name=str` | `str` |

### 3.6 系统辅助接口

| 规范名 | 说明 | 参数 | 返回 |
|--------|------|------|------|
| `heartbeat` | 管道心跳 | — | — |
| `organize` | 自组织编排 | — | `dict` |
| `compute` | 好奇心计算 | `concepts=dict`, `entropy=float` | `CuriosityState` |

---

## 四、接口注册配置（interface_registry.yaml）

配置文件路径：`configs/common/registries/interface_registry.yaml`

每个接口条目格式：

```yaml
interfaces:
  <canonical_name>:
    version: "1.0"            # 接口版本
    category: <category>     # 类别
    description: "说明"       # 简短描述
    parameters:              # 参数定义
      - name: <参数名>
        type: <类型>
        required: true/false
        default: <默认值>
    returns: <返回类型>       # 返回类型
    aliases:                 # 历史别名（非规范名）
      - <历史名1>
      - <历史名2>
    implements:
      - module: <模块类名>
        method: <实际方法名>
        notes: "备注"
```

---

## 五、未来接口命名规范

> **所有新增接口必须遵守以下规范，否则禁止合入主分支。**

### 5.1 命名规则

```
✅ 正确: train_step, query_state, persist_checkpoint, superpose_concepts
❌ 禁止: doTrain, train-step, TrainStep, _private_train
```

### 5.2 新增接口流程

```
1. 在 configs/interface_registry.yaml 中声明接口
2. 在 InterfaceRegistry 中注册
3. 填写 version / category / parameters / aliases
4. 在对应模块中实现
5. 运行验证: python scripts/verify_interface_registry.py
```

### 5.3 接口版本管理

| 版本号格式 | 含义 |
|-----------|------|
| `1.0` | 初始稳定版 |
| `1.1` | 向下兼容的功能增加 |
| `2.0` | 不兼容的重大变更 |
| `0.x` | 实验性接口（不稳定） |

---

## 六、接口冲突与别名映射

### 6.1 历史别名 → 规范名

| 历史别名（代码中已存在） | 规范名（唯一标准） | 类别 |
|----------------------|-----------------|------|
| `bootstrap` | `init` | orchestrator |
| `boot` | `init` | orchestrator |
| `get_state` | `query` | orchestrator |
| `health` | `query` | orchestrator |
| `get_status` | `query` | system |
| `report` | `query` | projector |
| `get_stats` | `query` | system |
| `summary` | `query` | system |
| `save_checkpoint` | `persist` | orchestrator |
| `backup` | `persist` | system |
| `stop` | `destroy` | orchestrator |
| `shutdown` | `destroy` | system |
| `cleanup` | `destroy` | sensor |
| `unified_train_step` | `train_step` | orchestrator |
| `start_auto_train` | `auto_train` | orchestrator |
| `unified_train_step` | `train_step` | orchestrator |
| `start_auto_train` | `auto_train` | orchestrator |
| `compute_hilbert_state` | `measure` | consciousness |
| `encode_superposition` | `superpose` | consciousness |
| `encode_concept` | `encode` | consciousness |
| `born_probabilities` | `born_probs` | consciousness |
| `get_state_snapshot` | `snapshot` | consciousness |
| `generate_curiosity_concepts` | `compute` | consciousness |

### 6.2 禁止使用的历史名（未来代码）

```
❌ bootstrap / boot        → 使用 init
❌ get_state / health      → 使用 query
❌ save_checkpoint / backup → 使用 persist
❌ stop / shutdown / cleanup → 使用 destroy
❌ unified_train_step       → 使用 train_step
❌ start_auto_train        → 使用 auto_train
❌ born_probabilities      → 使用 born_probs
❌ get_state_snapshot       → 使用 snapshot
```

---

## 七、接口验证命令

```bash
# 验证所有接口是否在 YAML 中注册
python scripts/verify_interface_registry.py

# 检查接口冲突
python -c "
from tiandao.L5_0_core.interface_registry import InterfaceRegistry
ir = InterfaceRegistry()
conflicts = ir.find_conflicts()
print(f'冲突: {conflicts}')
"

# 检查某个模块是否实现了所有规范接口
python -c "
from tiandao.L5_0_core.interface_registry import InterfaceRegistry
ir = InterfaceRegistry()
missing = ir.check_module_implements('SelfEvolvingOrchestrator')
print(f'缺失接口: {missing}')
"

# 列出所有规范接口
python -c "
from tiandao.L5_0_core.interface_registry import InterfaceRegistry
ir = InterfaceRegistry()
print('规范接口:', ir.list_canonical())
print('别名:', ir.list_aliases())
"
```

---

## 八、变更历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0.0 | 2026-06-21 | 初始版本 — 定义 5 大类别、17 个规范接口名、历史别名映射、注册配置格式 |
