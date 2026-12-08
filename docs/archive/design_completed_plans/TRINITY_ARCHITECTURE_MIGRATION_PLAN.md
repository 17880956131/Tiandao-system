# 三才四层架构迁移计划 — 魂魄体分离

> **版本**: v2.1
> **日期**: 2026-07-07
> **状态**: 🟢 已完成（共享根落地为 `common/`，非计划书中的 `foundation/`）
> **关联文档**: [AGENT_RULES.md](../.trae/rules/AGENT_RULES.md) | [SYSTEM_TREE_ARCHITECTURE.md](./SYSTEM_TREE_ARCHITECTURE.md) | [PYRAMID_DEPOSITION_ARCHITECTURE.md](./PYRAMID_DEPOSITION_ARCHITECTURE.md) | [COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md](./COGNITIVE_MATRIX_BRAIN_ARCHITECTURE.md)

> ⚠️ **命名落地说明**：本计划书原设计共享根包名为 `foundation/`，实际落地采用 **`common/`**（更中性、避免与原 `L3_0_foundation` 基类层概念混淆）。下文所有 `foundation/` 均已实现为 `src/common/`，`foundation.base` 对应 `common.L3_0_base`，基类层目录名已从 `L3_0_foundation/` 改为 `L3_0_base/`。

---

## 迁移完成总览（v2.0 补记 · 2026-07-06）

| 目标包 | 落地路径 | 状态 | 实测验证 |
|--------|---------|------|---------|
| 共享根 foundation/ | `src/common/`（L0~L5 七层） | ✅ 完成 | `from common import BaseModule` OK |
| 模型层 whole_brain/ | `src/whole_brain/`（assembler + interfaces） | ✅ 完成 | `from whole_brain.interfaces.soul import SoulInterface` OK |
| 系统层 tiandao/ | `src/systems/tiandao/`（薄壳重导出） | ✅ 完成 | 5 大层级目录已迁 common，仅留 `__init__.py` |
| 11 个 C4 子系统 | `src/systems/tianX/` | ✅ 完成 | 统一配置 `configs/systems/` |

**关键落地差异（相对原计划）**：
1. 共享根命名 `foundation/` → `common/`；
2. 系统层落位 `src/tiandao/` → `src/systems/tiandao/`（与 11 个 C4 子系统并列在 `src/systems/` 下）；
3. tiandao 的 L4_0_engines/L4_1_models/L5_0_core/L5_1_system/L5_2_services 全部迁入 `common/` 对应层级，tiandao 仅保留薄壳重导出确保旧路径兼容；
4. 通用连接算子下沉到 `common/L2_0_tools/connectors/`；
5. 装配器按规则 L 重命名（`brain_registry.py`→`registry.py`，`dynamic_brain_assembler.py`→`dynamic.py`）；
6. 基类层目录重命名：`L3_0_foundation/` → `L3_0_base/`（避免与共享根 `foundation/` 概念混淆）。

---

## 零、核心思想

### 0.1 三才框架

中国哲学"魂魄体"三才对应系统三层：

```
魂（思维主体）= whole_brain/   全脑认知意识模型
魄（形体功能）= tiandao/       天道系统
体（物理载体）= 硬件层          GPU/CPU/RAM
```

- **魂指挥魄**：模型决定"想什么"，系统执行"怎么跑"
- **魄管理体**：系统适配硬件，分配资源
- **魂不碰体**：模型不直接接触硬件，通过系统间接获取参数

### 0.2 四层架构

```
第4层：业务系统层（11个平级子系统）    src/systems/tianwang/ src/systems/tianshu/ ...
第3层：天道系统层（魄）               src/systems/tiandao/
第2层：模型层（魂）                   src/whole_brain/
第1层：共享基类层（根）               src/common/
```

### 0.3 三层工作模式

| 层 | 包 | 工作方式 | 类比 |
|----|-----|---------|------|
| 共享层 | common/ | 金字塔下沉（造零件） | 积木工厂 |
| 模型层 | whole_brain/ | 配置组装（搭积木） | 设计图 |
| 系统层 | systems/tiandao/ | 调度驱动（开工厂） | 工厂运营 |

---

## 一、当前问题诊断

### 1.1 魂魄不分

当前模型代码混在天道系统包里：

```
src/tiandao/
├── L0_0_adapters/        ← 共享，但藏在tiandao里
├── L1_0_definitions/     ← 共享，但藏在tiandao里
├── L2_0_tools/           ← 共享，但藏在tiandao里
├── L3_0_foundation/      ← 共享，但藏在tiandao里
├── L4_0_engines/         ← 天道专属
├── L4_1_models/          ← 模型代码（魂）藏在魄里！
├── L5_0_core/            ← 天道专属
├── L5_1_system/          ← 天道专属
└── L5_2_services/        ← 天道专属
```

**问题**：
1. 模型和系统代码混在同一个包，迁移时无法独立抽取
2. 11个子系统要 `import tiandao.L3...` 才能用基类，名分不对
3. 共享层"属于"tiandao，但它应该是公共的
4. 模型无法独立于系统存在

### 1.2 组件和架构混在一起

L4_1_models/ 里混了两类东西：

```
L4_1_models/
├── snn/                    ← 通用组件（零件）
├── neural/                 ← 通用组件（零件）
├── cognitive/attention/    ← 通用组件（零件）
├── cognitive/liquid/       ← 通用组件（零件）
├── cognitive/matrix/       ← 模型特有架构（设计图）
├── cognitive/hilbert/      ← 模型特有架构（设计图）
└── cognitive/quantum/      ← 模型特有架构（设计图）
```

**问题**：零件和设计图混在一起，导致零件无法被其他系统复用。

---

## 二、目标架构

> ⚠️ 下文目标架构原设计共享根为 `foundation/`、`components/`。实际落地已统一为 `src/common/`，并按七层规范命名为 `L0_0_adapters`、`L1_0_definitions`、`L2_0_tools`、`L3_0_base`、`L4_0_engines`。系统层原设计为 `src/tiandao/`，实际落地为 `src/systems/tiandao/`（与 11 个 C4 子系统并列）。

### 2.1 顶层目录结构（落地版）

```
src/
├── common/                   ← 第1层：共享根（所有积木）
│   ├── L0_0_adapters/         L0 硬件适配
│   ├── L1_0_definitions/      L1 类型常量
│   ├── L2_0_tools/            L2 工具
│   ├── L3_0_base/             L3 基类
│   └── L4_0_engines/          L4 通用组件 ★ 新增
│       ├── neural/             神经网络架构
│       ├── snn/                脉冲神经网络
│       ├── attention/          注意力机制
│       ├── encoders/           编码器集合
│       ├── decoders/           解码器集合
│       ├── liquid/             液态计算
│       ├── memory/             记忆组件
│       ├── learning/           学习算法
│       ├── world_model/        世界模型
│       └── reasoning/          推理组件
│
├── whole_brain/              ← 第2层：模型（魂，设计图）
│   ├── core/                  认知矩阵核心
│   ├── hilbert/               希尔伯特意识空间
│   ├── quantum/               量子认知系统
│   ├── assembly/              全脑动态组装
│   ├── consciousness/         意识涌现层
│   ├── interfaces/            标准接口（与魄交互）
│   └── configs/               配置文件
│
├── systems/tiandao/          ← 第3层：系统（魄，工厂）
│   ├── engines/               引擎（执行机构）
│   ├── system/                系统入口
│   └── services/              对外服务
│
└── systems/[11个子系统]      ← 第4层：业务系统
    tianwang/  tianshu/  tianbing/  ...
```

### 2.2 依赖方向（严格单向）

```
子系统(第4层) → systems/tiandao(第3层) → whole_brain(第2层) → common(第1层)
                                              ↑
                                      所有组件都在这里
                               谁都不许绕过 common 自建组件
```

**关键规则**：
- whole_brain **不依赖** tiandao（魂不需要知道魄的存在）
- tiandao **依赖** whole_brain（魄加载魂）
- 所有人都依赖 common，common 不依赖任何人

### 2.3 三层的所有权分配

| 分类 | 归谁拥有 | 归谁管理 | 接口 |
|------|---------|---------|------|
| 数据（State） | 魂（模型） | 魄（系统） | get_state / set_state |
| 权重（Weights） | 魂（模型） | 魄（系统） | get_weights / set_weights |
| 参数（Params） | 魂（模型） | 魄+配置 | configure(config) |
| 逻辑计算 | 魂（模型） | 魂自己 | think() / learn() |
| 服务机制 | 魄（系统） | 魄自己 | load / save / schedule |
| 硬件适配 | 魄（系统） | 魄自己 | scan_hardware / allocate |

---

## 三、迁移映射表

### 3.1 foundation/ 迁入清单

| 现有位置 | 迁移到 | 说明 |
|---------|-------|------|
| `tiandao/L0_0_adapters/` | `foundation/adapters/` | 硬件适配器 |
| `tiandao/L1_0_definitions/` | `foundation/definitions/` | 类型、常量 |
| `tiandao/L2_0_tools/` | `foundation/tools/` | 工具层 |
| `tiandao/L3_0_foundation/` | `foundation/base/` | 基类层 |
| `tiandao/L4_1_models/snn/` | `foundation/components/snn/` | SNN 通用组件 |
| `tiandao/L4_1_models/neural/` | `foundation/components/neural/` | 神经网络架构 |
| `tiandao/L4_1_models/cognitive/attention/` | `foundation/components/attention/` | 注意力机制 |
| `tiandao/L4_1_models/cognitive/liquid/` | `foundation/components/liquid/` | 液态计算 |
| `tiandao/L4_1_models/cognitive/sensory/` | `foundation/components/encoders/` | 感觉编码器 |
| `tiandao/L4_1_models/cognitive/language/` | `foundation/components/encoders/language/` | 语言编码器 |
| `tiandao/L4_1_models/audio/` | `foundation/components/encoders/audio/` | 音频编解码 |
| `tiandao/L4_1_models/perception/` | `foundation/components/encoders/` | 感知编码器 |
| `tiandao/L4_1_models/reinforcement_learning/` | `foundation/components/learning/` | 强化学习 |
| `tiandao/L4_1_models/jepa/` | `foundation/components/world_model/` | JEPA 世界模型 |
| `tiandao/L4_1_models/cognitive/reasoning/` | `foundation/components/reasoning/` | 推理组件 |
| `tiandao/L4_1_models/cognitive/memory/` | `foundation/components/memory/` | 记忆组件 |

### 3.2 whole_brain/ 迁入清单

| 现有位置 | 迁移到 | 说明 |
|---------|-------|------|
| `tiandao/L4_1_models/cognitive/matrix/` | `whole_brain/core/` | 认知矩阵核心 |
| `tiandao/L4_0_engines/cognitive/hilbert/` | `whole_brain/hilbert/` | 希尔伯特意识空间 |
| `tiandao/L4_1_models/cognitive/quantum/` | `whole_brain/quantum/` | 量子认知系统 |
| `tiandao/L4_1_models/cognitive/dream/` | `whole_brain/consciousness/` | 梦境巩固 |
| `tiandao/L4_0_engines/modeling/dynamic_brain_assembler.py` | `whole_brain/assembly/` | 动态脑区组装器 |
| `tiandao/L4_0_engines/modeling/component_registry.py` | `whole_brain/assembly/` | 组件注册表 |
| `configs/cognitive_matrix_assembly.yaml` | `whole_brain/configs/` | 脑区组装配置 |

### 3.3 tiandao/ 保留清单

| 保留位置 | 新位置（去L前缀） | 说明 |
|---------|-----------------|------|
| `tiandao/L4_0_engines/`（排除hilbert/modeling） | `tiandao/engines/` | 天道引擎 |
| `tiandao/L5_0_core/` | `tiandao/core/` | 天道核心 |
| `tiandao/L5_1_system/` | `tiandao/system/` | 天道系统入口 |
| `tiandao/L5_2_services/` | `tiandao/services/` | 天道对外服务 |

---

## 四、执行步骤

### 步骤1：建 foundation/ 包（实际落地为 common/）

> ⚠️ 本节为迁移过程记录。实际落地时，所有 `src/foundation/` 已创建为 `src/common/`，`foundation/{adapters,definitions,tools,base,components}` 对应 `common/{L0_0_adapters,L1_0_definitions,L2_0_tools,L3_0_base,L4_0_engines}`。

```
1. 创建 src/common/ 目录
2. 创建 __init__.py（懒加载聚合）
3. 从 tiandao/L0_0_adapters/ → common/L0_0_adapters/
4. 从 tiandao/L1_0_definitions/ → common/L1_0_definitions/
5. 从 tiandao/L2_0_tools/ → common/L2_0_tools/
6. 从 tiandao/L3_0_foundation/ → common/L3_0_base/
7. 从 tiandao/L4_1_models/ 提取通用组件 → common/L4_0_engines/
8. 每个子目录创建 __init__.py
9. 顶层 __init__.py 导出 BaseModule 等核心符号
```

**验证**：
```bash
python -c "from common import BaseModule; print('OK')"
python -c "from common.L4_1_models.snn import LIFEnsemble; print('OK')"
```

### 步骤2：建 whole_brain/ 包

```
1. 创建 src/whole_brain/ 目录
2. 创建 __init__.py
3. 从 tiandao/L4_1_models/cognitive/matrix/ → whole_brain/core/
4. 从 tiandao/L4_0_engines/cognitive/hilbert/ → whole_brain/hilbert/
5. 从 tiandao/L4_1_models/cognitive/quantum/ → whole_brain/quantum/
6. 从 tiandao/L4_0_engines/modeling/ → whole_brain/assembly/
7. 创建 whole_brain/interfaces/ 标准接口
8. 迁移配置文件到 whole_brain/configs/
9. 更新组件 class_path 指向 foundation/components/
```

**验证**：
```bash
python -c "from whole_brain.core import CognitiveMatrixCore; print('OK')"
python -c "from whole_brain.interfaces import SoulInterface; print('OK')"
```

### 步骤3：瘦身 tiandao/

```
1. 删除已迁移的 L0-L3 目录（保留 __init__.py 兼容层，重导到 foundation）
2. 删除已迁移的 L4_1_models 中的通用组件
3. 删除已迁移的 L4_1_models/cognitive/matrix/ 等模型架构
4. 重命名 L4_0_engines/ → engines/
5. 重命名 L5_0_core/ → core/
6. 重命名 L5_1_system/ → system/
7. 重命名 L5_2_services/ → services/
8. tiandao/__init__.py 更新导出
```

**验证**：
```bash
python -c "from tiandao.system import TiandaoSystem; print('OK')"
python -c "from tiandao.services import ChatAPI; print('OK')"
```

### 步骤4：更新全项目 import

```
1. 全项目搜索替换：
   from tiandao.L3_0_foundation → from common.base
   from tiandao.L2_0_tools → from common.tools
   from tiandao.L1_0_definitions → from common.definitions
   from tiandao.L0_0_adapters → from common.adapters

2. 模型相关替换：
   from tiandao.L4_1_models.cognitive.matrix → from whole_brain.core
   from tiandao.L4_1_models.cognitive.hilbert → from whole_brain.hilbert
   from tiandao.L4_1_models.cognitive.quantum → from whole_brain.quantum
   from tiandao.L4_1_models.snn → from common.L4_1_models.snn
   from tiandao.L4_1_models.neural → from common.L4_1_models.neural

3. 系统相关替换：
   from tiandao.L5_0_core → from tiandao.core
   from tiandao.L5_1_system → from tiandao.system
   from tiandao.L5_2_services → from tiandao.services

4. 11个子系统的 import 更新
5. 配置文件中的 class_path 更新
```

### 步骤5：兼容层（过渡期）

在 tiandao/ 保留过渡 __init__.py：

```python
# tiandao/L3_0_foundation/__init__.py（过渡兼容）
"""兼容层 — 已迁移到 foundation.base，未来版本删除"""
from common.base import *  # noqa
```

过渡期结束后（下个大版本）删除兼容层。

### 步骤6：验证

```bash
# 语法检查
python -m py_compile src/common/__init__.py
python -m py_compile src/whole_brain/__init__.py
python -m py_compile src/systems/tiandao/__init__.py

# 导入测试
python -c "from common import BaseModule; print('common OK')"
python -c "from whole_brain.core import CognitiveMatrixCore; print('whole_brain OK')"
python -c "from tiandao.system import TiandaoSystem; print('tiandao OK')"

# 集成验证
python scripts/verify_integration.py

# 循环依赖检测
python scripts/detect_circular_deps.py

# 动态组装验证
python scripts/_verify_dynamic_assembly.py
```

---

## 五、标准接口设计

### 5.1 魂的接口（whole_brain/interfaces/soul.py）

```python
class SoulInterface:
    """魂的标准接口 — 魄通过这个接口与魂交互"""

    def awaken(self, hw_profile, resource_quota, config) -> bool:
        """唤醒 — 魄加载魂时调用，魂根据参数动态组装"""
        ...

    def think(self, perception) -> Thought:
        """思考 — 接收感知，产生思维"""
        ...

    def learn(self, experience) -> None:
        """学习 — 从经验中成长"""
        ...

    def sleep(self) -> None:
        """休眠 — 记忆巩固"""
        ...

    def get_state(self) -> SoulState:
        """获取状态快照 — 魄用来保存checkpoint"""
        ...

    def set_state(self, state: SoulState) -> None:
        """恢复状态 — 魄从checkpoint恢复"""
        ...

    def get_weights(self) -> SoulWeights:
        """获取权重 — 魄用来保存训练结果"""
        ...

    def set_weights(self, weights: SoulWeights) -> None:
        """加载权重 — 魄从checkpoint加载"""
        ...

    def shutdown(self) -> None:
        """关闭 — 魄销毁魂之前调用"""
        ...
```

### 5.2 魄的接口（tiandao/system/soul_host.py）

```python
class SoulHost:
    """魄的宿主接口 — 管理魂的生命周期"""

    def load_soul(self, soul_config: dict) -> SoulInterface:
        """加载魂 — 根据配置实例化并唤醒魂"""
        ...

    def save_checkpoint(self, path: str) -> None:
        """保存checkpoint — 从魂提取状态和权重"""
        ...

    def load_checkpoint(self, path: str) -> None:
        """加载checkpoint — 把状态和权重推给魂"""
        ...

    def schedule_tick(self, callback) -> None:
        """调度tick — 按固定频率驱动魂思考"""
        ...
```

---

## 六、演化规则

### 6.1 新增组件的放置规则

| 新东西类型 | 放哪里 | 怎么放 |
|-----------|-------|--------|
| 新通用算法 | foundation/components/ | 同类≤3直接加文件，≥4建variants/ |
| 新模型架构 | whole_brain/ | 同类≤2直接加文件，≥3建variants/ |
| 新系统服务 | tiandao/ | 按功能分目录 |
| 新计算结构 | foundation/components/ | 新建子目录 |

### 6.2 更新现有组件

| 更新类型 | 怎么做 |
|---------|--------|
| Bug修复 | 直接改原文件 |
| 性能优化 | 直接改原文件 |
| 功能增强 | 直接改原文件，加方法 |
| 新方向 | 建 variant，不改原文件 |
| 组件淘汰 | 标记 @deprecated，下版本删 |

### 6.3 配置驱动

```yaml
# whole_brain/configs/brain_assembly.yaml
components:
  attention:
    class_path: foundation.components.attention.variants.fourhead
    params: {d_model: 256, n_heads: 4}
  snn:
    class_path: foundation.components.snn.lif
    params: {threshold: 0.5}

# 换组件只改 class_path，不改代码
```

---

## 七、风险与缓解

| 风险 | 缓解措施 |
|------|---------|
| import 路径全项目要改 | 保留过渡兼容层（重导出），分批迁移 |
| 迁移中代码不可用 | 每步验证，确保旧路径仍可用 |
| 配置文件路径变化 | 同步更新 path_registry.yaml |
| 11个子系统 import 更新 | 批量脚本处理 |
| 循环依赖风险 | 每步检测 detect_circular_deps.py |

---

## 八、验收标准

- [x] `from common import BaseModule` 可用
- [x] `from whole_brain.assembler.registry import *` 可用（认知矩阵组件注册表）
- [x] `from whole_brain.interfaces.soul import SoulInterface` 可用
- [x] `src/systems/tiandao/` 系统层保留薄壳重导出，旧路径可用
- [x] 11个子系统可正常 import common
- [x] verify_integration.py 通过（ALL CHECKS PASSED）
- [x] detect_circular_deps.py 通过（0循环）
- [x] 旧 import 路径通过兼容层仍可用

> **落地偏差**：`whole_brain.core.CognitiveMatrixCore` 在本次落地中未单列 `core/` 子包，认知矩阵核心通过 `common.L4_1_models.matrix` + `whole_brain.assembler` 组装实现；`SoulInterface` 落位 `whole_brain/interfaces/soul.py`。

---

## 九、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v2.0 | 2026-07-06 | 迁移完成收尾：状态 🔴待执行→🟢已完成；新增「迁移完成总览」记录落地路径与实测验证；标注共享根 foundation/→common/、系统层落位 src/systems/tiandao/ 的命名差异；验收清单全部勾选；补记通用连接算子下沉 + 装配器规则 L 重命名 |
| v1.0 | 2026-07-05 | 初始版本 — 三才四层架构迁移计划 |
