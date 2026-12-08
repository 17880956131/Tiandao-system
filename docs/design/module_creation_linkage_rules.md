# 模块创建联动规则 — 完整方法文档

> **文档版本**: v2.0.0
> **创建日期**: 2026-07-23
> **状态**: 🟢 生效中
> **适用范围**: 所有新建模块/组件/算法的完整创建流程
>
> **核心定位**: 本文是新模块从"想法→代码→配置→接线→激活→验证"的全链路联动规则，
> 明确每一步要改哪些文件、改什么内容、按什么顺序、怎么验证。
>
> <!-- 教学示例 2026-08-17 死路径治理核查：本文档 Step 1/2 教程中的虚构模块路径（src/common/L4_1_models/attention/variants/my_sparse_attn.py <!-- 死路径治理核查 -->、src/common/L4_1_models/sensory/my_new_encoder.py <!-- 死路径治理核查 -->、src/common/L4_1_models/attention/variants/sparse_attention.py <!-- 死路径治理核查 -->）为教学示例，非真实代码引用，不计入死路径统计 -->
>
> **v2.0 重大更新**: 新增 `@module` 注释标记驱动模式。
> 在类的 docstring 中声明 `@module:` YAML 块，系统启动时自动扫描并同步所有配置，
> 金字塔重构时只需移动代码 + 更新注释，无需手动改任何 yaml。
>
> **关联文档**:
> - [NEW_MODULE_COMPONENT_GUIDELINES.md](design/NEW_MODULE_COMPONENT_GUIDELINES.md) — 判断流程与检查清单（前置阅读）
> - [PYRAMID_DEPOSITION_ARCHITECTURE.md](design/PYRAMID_DEPOSITION_ARCHITECTURE.md) — 金字塔沉积架构总纲
> - [case_module_path_mapping.md](case_module_path_mapping.md) — 路径映射与三层治理方案
> - [CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md](design/CONCEPT_VARIANT_GOVERNANCE_AND_BASECLASS_PLAN.md) — 概念变体治理与基类下沉

---

## 零、一句话总览

```
新模块创建 = 写代码 + 写注释 + 验证激活
             ↑         ↑         ↑
           Step 1   Step 2    Step 3
          (代码)   (@module)  (验证)

@module注释自动同步 →  module_id + 别名 + 等价表 + 变体表 + 元数据
```

**推荐模式**：v2.0 注释驱动模式——只需写代码 + 加 `@module` 注释，其余配置自动同步。
**传统模式**：v1.0 手动配置模式——每个配置文件手动改（本文档 Step 2~6 保留为参考）。

---

## 一、注释驱动模式（推荐 v2.0）

> **一句话**：在类的 docstring 中写 `@module:` YAML 块，系统启动时自动扫描并同步所有配置。
> 金字塔重构、路径变化、别名变更——全部只改代码注释，配置自动跟上。

### 1.1 基本格式

在模块类的 docstring 中加入 `@module:` 标记，后跟 YAML 格式的元信息：

```python
class MyNewEncoder(BaseModule):
    """新编码器 — 一句话功能描述

    @module:
      module_id: tiandao.my_new_encoder
      type: component
      layer: 4
      description: "新编码器 — 特征编码"
      aliases: [MyEncoder, OldEncoder]
      equivalence: vision_encoder
      variant_family: sparse_attention
      variant_name: block
      init_params: [input_dim, hidden_dim, dropout]
      forward_params: [x, mask]
      requires_modules: [consciousness_bridge]
      status: active
      generation: 3
    """
    ...
```

### 1.2 字段说明与自动同步目标

| 字段 | 说明 | 自动同步到 |
|------|------|-----------|
| `module_id` | 模块唯一ID | `module_id → python_path` 索引 |
| `type` | 模块类型 | `class_name → module_type` 索引 |
| `layer` | 金字塔层级 | `class_name → layer` 索引 |
| `description` | 中文描述 | `class_name → description` 索引 |
| `aliases` | 别名列表 | 别名索引 + 逻辑名索引 + 概念等价表 |
| `equivalence` | 所属等价族 | 概念等价注册表（`concept_equivalence`） |
| `variant_family` | 变体族名 | 变体接线组合表（`concept_variants`） |
| `variant_name` | 变体名 | 变体接线组合表（`concept_variants`） |
| `init_params` | 初始化参数 | 变体接线的 `wiring.init_params` |
| `forward_params` | 前向参数 | 变体接线的 `wiring.forward_params` |
| `requires_modules` | 依赖模块 | 变体接线的 `wiring.requires_modules` |
| `status` | 状态 | 变体状态（`active`/`deprecated`） |
| `generation` | 代数 | 变代代数字段 |

### 1.3 工作原理

```
系统启动
    │
    ▼
ConfigIntegrator 初始化
    │
    ├─ 加载 module_registry.yaml       ← 手动配置（优先级高）
    ├─ 加载 concept_equivalence.yaml   ← 手动配置（优先级高）
    ├─ 加载 concept_variants.yaml      ← 手动配置（优先级高）
    │
    └─ 自动扫描 src/common 下所有 .py 文件
         │
         ├─ 提取 BaseModule 子类
         ├─ 解析 docstring 中的 @module: 块
         ├─ 合并到各索引（注释补充，不覆盖已有配置）
         │
         └─ 结果：手动配置 + 注释自动发现 = 完整索引
```

**优先级规则**：手动 yaml 配置 > 注释自动发现。
如果 yaml 中已有定义，注释只做补充，不会覆盖。

### 1.4 完整示例：从零创建一个模块

**只需 3 步：**

```python
# Step 1: 写代码 + 加注释
# 文件: src/common/L4_1_models/attention/variants/my_sparse_attn.py <!-- 死路径治理核查 -->

from common.L3_0_base.foundation.base_module import BaseModule
import torch.nn as nn

class MySparseAttention(BaseModule):
    """我的稀疏注意力 — Top-K稀疏策略

    @module:
      module_id: tiandao.my_sparse_attention
      type: component
      layer: 4
      description: "我的稀疏注意力模块，Top-K稀疏策略"
      aliases: [MySparseAttn, TopKSparseAttention]
      equivalence: sparse_attention
      variant_family: sparse_attention
      variant_name: topk
      init_params: [d_model, num_heads, top_k, dropout]
      forward_params: [x, mask]
      requires_modules: []
      status: active
      generation: 1
    """

    def __init__(self, d_model=512, num_heads=8, top_k=64, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.top_k = top_k
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout)

    def forward(self, x, mask=None):
        return self.attn(x, x, x, key_padding_mask=mask)[0]
```

```python
# Step 2: 在 wiring_rules.yaml 中用 variant_family 声明接线
# （也可以跳过，用模块名直接接线）
#
# - id: bootstrap_my_sparse_attention
#   source: bootstrap_initiator
#   target: my_sparse_attention
#   via: invoke
#   priority: 105
#   component:
#     variant_family: sparse_attention
#     variant_name: topk
#     target_attr: "_extension_modules"
#     target_key: "my_sparse_attention"
#     init_args:
#       d_model: 512
#       num_heads: 8
#       top_k: 64
#     description: "我的稀疏注意力启动初始化"
```

```bash
# Step 3: 验证
python -c "
from common.L1_0_definitions.config.integrator import ConfigIntegrator
ci = ConfigIntegrator.get_instance()
print(ci.get_real_module('tiandao.my_sparse_attention'))  # 用module_id查
print(ci.get_real_module('MySparseAttn'))                  # 用别名查
print(ci.get_variant('sparse_attention', 'topk'))           # 用变体查
"
```

### 1.5 金字塔重构时的操作

以前重构需要改 5+ 个文件，现在只改 1 个：

| 场景 | 以前要改什么 | 现在要改什么 |
|------|-------------|-------------|
| 模块移动到另一层 | 代码 + module_registry.yaml + wiring_rules.yaml + call_specs.yaml + alias_registry.yaml | 代码 + @module 中的 `layer` 字段 |
| 类名变更 | 代码 + 所有引用 + 多个配置文件 | 代码 + @module 中的 `aliases` 加旧名 |
| 新增变体 | concept_variants.yaml + wiring_rules.yaml | 新类 + @module 声明 variant_family/variant_name |
| 概念等价 | concept_equivalence.yaml | @module 声明 equivalence + aliases |
| 路径变更 | module_registry.yaml + 所有引用 | 代码移动 + 注释自动发现新路径 |

### 1.6 注释驱动 vs 手动配置

| 维度 | 注释驱动（推荐） | 手动配置 |
|------|----------------|---------|
| 维护成本 | 低（只改代码） | 高（改N个yaml） |
| 同步及时性 | 启动时自动同步 | 需手动改 |
| 金字塔重构友好 | ✅ 极高 | ❌ 容易遗漏 |
| 适合场景 | 日常开发、快速迭代 | 稳定模块、权威声明 |
| 优先级 | 低（补充） | 高（权威） |
| 两者关系 | 互补，不冲突 | 互补，不冲突 |

**最佳实践**：
- 新模块/实验性模块 → 用 `@module` 注释驱动，快速迭代
- 稳定核心模块 → 同时加 yaml 配置和注释，yaml 作为权威声明
- 金字塔重构时 → 只改代码位置和注释，配置自动跟上

---

## 二、联动文件全景图

新模块创建最多需要联动以下 **10 个配置文件**，按必选/可选分类：

### 2.1 必选联动（每次都要改）

| 序号 | 文件 | 作用 | 何时改 |
|:----:|------|------|--------|
| ① | `src/common/L{N}_*/...py` | 源代码实现 | Step 1: 写代码 |
| ② | `configs/model/module_registry/_index.yaml` | 模块ID注册 | Step 2: 注册身份 |
| ③ | `configs/model/wiring/wiring_rules.yaml` | bootstrap实例化规则 | Step 3: 声明接线 |
| ④ | `configs/model/wiring/call_specs.yaml` | 运行时方法调用编排 | Step 4: 配置调用 |

### 1.2 条件联动（视情况改）

| 序号 | 文件 | 作用 | 触发条件 |
|:----:|------|------|----------|
| ⑤ | `configs/common/registries/alias_registry.yaml` | 别名 + 薄壳路径映射 | 模块有别名或路径迁移时 |
| ⑥ | `configs/common/registries/concept_equivalence.yaml` | 概念等价声明 | 存在不同类名实现同一功能时 |
| ⑦ | `configs/common/registries/concept_variants.yaml` | 变体接线组合声明 | 同一概念有多种接线方式时 |
| ⑧ | `configs/systems/architecture/foundation_baseclasses.yaml` | 基类注册 | 新建基类/抽象类时 |
| ⑨ | `configs/common/path/path_registry.yaml` | 路径注册 | 需要稳定逻辑名映射时 |
| ⑩ | `configs/model/wiring/wiring_groups.yaml` | 接线分组 | 模块属于某个功能组时 |

### 1.3 联动关系图

```
                    ┌─────────────────────────────────┐
                    │       新模块创建流程              │
                    └────────────┬────────────────────┘
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
    ┌─────────┐            ┌──────────┐            ┌──────────┐
    │ Step 1  │            │ Step 2   │            │ Step 3   │
    │ 写代码   │            │ 注册身份  │            │ 声明接线  │
    │ ①源代码  │            │②注册表    │            │③接线规则  │
    └────┬────┘            └────┬─────┘            └────┬─────┘
         │                      │                       │
         │               ┌──────┴──────┐                │
         │               ▼             ▼                │
         │          ⑤别名表      ⑨路径注册表             │
         │          ⑧基类表                            │
         │                                             │
         └───────────────────────┬─────────────────────┘
                                 ▼
                          ┌──────────────┐
                          │   Step 4     │
                          │  配置调用     │
                          │ ④调用规格     │
                          │ ⑩接线分组     │
                          └──────┬───────┘
                                 │
                    ┌────────────┼────────────┐
                    ▼            ▼            ▼
              ┌──────────┐ ┌──────────┐ ┌──────────┐
              │ Step 5   │ │ ⑥等价表  │ │ ⑦变体表  │
              │ 概念治理  │ │ (如有)   │ │ (如有)   │
              └────┬─────┘ └──────────┘ └──────────┘
                   ▼
              ┌──────────┐
              │ Step 6   │
              │ 验证激活  │
              └──────────┘
```

---

## 二、Step 1: 写代码

### 2.1 确定层级

按 [NEW_MODULE_COMPONENT_GUIDELINES.md](design/NEW_MODULE_COMPONENT_GUIDELINES.md) 的判断流程确定层级：

| 它是什么 | 放哪层 | 路径前缀 |
|---------|--------|---------|
| 类型/常量/枚举 | L1 | `src/common/L1_0_definitions/` |
| 工具函数 | L2 | `src/common/L2_0_tools/` |
| 基类/接口 | L3 | `src/common/L3_0_base/` |
| 引擎/算法实现 | L4 | `src/common/L4_0_engines/` |
| 模型组件 | L4 | `src/common/L4_1_models/` |
| 核心编排 | L5 | `src/common/L5_0_core/` |
| 业务系统 | L6 | `systems/{系统名}/` |

### 2.2 代码模板

新模块 **必须** 继承 `BaseModule`（或其子类），以获得统一的生命周期管理：

```python
# src/common/L4_1_models/sensory/my_new_encoder.py <!-- 死路径治理核查 -->

from common.L3_0_base.foundation.base_module import BaseModule
from typing import Optional, Dict, Any
import torch.nn as nn


class MyNewEncoder(BaseModule):
    """新编码器 — 一句话描述功能"""

    def __init__(self, input_dim: int = 256, hidden_dim: int = 512, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Linear(input_dim, hidden_dim)

    def forward(self, x, mask=None):
        """前向传播 — 签名必须与 call_specs.yaml 中的 call_args 匹配"""
        out = self.net(x)
        if mask is not None:
            out = out * mask
        return out

    def encode(self, x):
        """编码方法 — 如果 call_specs.yaml 中调用了 encode，则必须实现"""
        return self.forward(x)
```

### 2.3 代码检查清单

- [ ] 继承 `BaseModule` 或其子类
- [ ] `forward` 方法签名与后续 `call_specs.yaml` 的 `call_args` 一致
- [ ] 如果 `call_specs.yaml` 中调用了 `encode`/`tick`/`compute_reward` 等方法，对应方法已实现
- [ ] 所有 `__init__` 参数有默认值（支持无参实例化）
- [ ] `from typing import Optional, Dict` 等类型导入完整
- [ ] 依赖方向正确（只 import 更底层的模块）

---

## 三、Step 2: 注册身份

### 3.1 注册到 module_registry.yaml

在 [module_registry.yaml](../configs/module_registry.yaml) 的 `modules` 列表中添加条目：

```yaml
modules:
  # ... 已有模块 ...
  - module_id: tiandao.my_new_encoder    # 唯一ID，格式: {系统}.{功能名}
    python_path: common.L4_1_models.sensory.my_new_encoder  # 实际导入路径
    module_type: component               # core/package/component/module/algorithm
    description: "新编码器 — 特征编码"
    aliases:                             # 可选：别名列表
      - MyEncoder
      - NewEncoder
    layer: 4                             # 金字塔层级 (0-6)
```

### 3.2 字段说明

| 字段 | 必填 | 说明 | 示例 |
|------|:----:|------|------|
| `module_id` | ✅ | 全局唯一ID | `tiandao.my_new_encoder` |
| `python_path` | ✅ | Python导入路径（不含src前缀） | `common.L4_1_models.sensory.my_new_encoder` |
| `module_type` | ✅ | 模块类型 | `core`/`package`/`component`/`module`/`algorithm` |
| `description` | ✅ | 中文描述 | `"新编码器"` |
| `aliases` | ❌ | 别名列表 | `[MyEncoder, NewEncoder]` |
| `layer` | ✅ | 金字塔层级 | `0`~`6` |

### 3.3 条件：注册别名（如有）

如果模块有别称或旧名，还需在 [alias_registry.yaml](../configs/alias_registry.yaml) 中添加：

```yaml
# 如果是路径迁移（旧路径→新路径），加到薄壳映射：
l4_1_models_thin_map:
  my_old_encoder: common.L4_1_models.sensory.my_new_encoder

# 如果是概念别名，加到 concept_aliases：
concept_aliases:
  my_new_encoder:
    canonical: MyNewEncoder
    aliases: [MyEncoder, OldEncoder]
```

### 3.4 条件：注册基类（如是新基类）

如果新建的是基类/抽象类，还需在 [foundation_baseclasses.yaml](../configs/foundation_baseclasses.yaml) 中注册：

```yaml
baseclasses:
  sensory:
    description: "感知层基类"
    items:
      BaseEncoder:
        path: foundation/base_encoder.py
        desc: "所有编码器的基类"
        aliases: [编码器基类, EncoderBase]
```

---

## 四、Step 3: 声明接线

### 4.1 添加 bootstrap 实例化规则

在 [wiring_rules.yaml](../configs/wiring/wiring_rules.yaml) 中添加 bootstrap 规则，让系统启动时自动实例化此模块：

```yaml
- id: bootstrap_my_new_encoder          # 规则ID，格式: bootstrap_{模块名}
  source: bootstrap_initiator           # 固定值，标识这是启动初始化
  target: my_new_encoder                # 目标模块名
  via: invoke                           # 固定值，标识实例化方式
  priority: 100                         # 优先级（越小越先执行）
  component:                            # 组件配置
    import_path: common.L4_1_models.sensory.my_new_encoder  # 导入路径
    class_name: MyNewEncoder            # 类名
    target_attr: "_extension_modules"   # 挂载到 bootstrap 对象的属性
    target_key: "my_new_encoder"        # 挂载键名
    init_args:                          # 实例化参数
      input_dim: 256
      hidden_dim: 512
    description: "新编码器启动初始化"
```

### 4.2 使用 variant_family 简化接线（推荐）

如果模块属于某个变体族，可以用逻辑名 + variant 标签代替硬编码路径：

```yaml
- id: bootstrap_four_head_attention
  source: bootstrap_initiator
  target: four_head_attention
  via: invoke
  priority: 100
  component:
    variant_family: four_head_attention  # 变体族名（来自 concept_variants.yaml）
    variant_name: optimized              # 变体名（不填用 default）
    target_attr: "_extension_modules"
    target_key: "four_head_attention"
    init_args:                           # 只需提供该变体声明的 init_params
      d_model: 512
      num_heads: 8
      dropout: 0.1
      use_intent: true
    description: "四头注意力(优化版)启动初始化"
```

**优势**：路径和类名由变体表管理，金字塔重构时只需更新变体表，不改接线规则。

### 4.3 添加到接线分组（如适用）

如果模块属于某个功能组，在 [wiring_groups.yaml](../configs/wiring/wiring_groups.yaml) 中声明：

```yaml
module_groups:
  sensory_pipeline:
    description: "感知流水线模块组"
    modules:
      - vision_encoder
      - audio_encoder
      - my_new_encoder           # ← 新增
    shared_deps: [preprocessor]
```

### 4.4 接线规则检查清单

- [ ] `import_path` 与实际代码路径一致（或用 `variant_family` 代替）
- [ ] `class_name` 与代码中的类名一致
- [ ] `init_args` 的 key 与 `__init__` 参数名一致
- [ ] `priority` 不与同层模块冲突
- [ ] `target_attr` 和 `target_key` 指向正确的挂载点

---

## 五、Step 4: 配置调用

### 5.1 添加调用规格

在 [call_specs.yaml](../configs/wiring/call_specs.yaml) 中声明运行时如何调用此模块：

```yaml
my_new_encoder:                         # 模块逻辑名（与 module_registry 的 module_id 对应）
  - call_site: encode_pre               # 调用时机：encode阶段前置
    call_method: forward                # 调用的方法名
    call_args:                          # 参数映射（左=方法参数名, 右=运行时状态key）
      x: input_features
      mask: attention_mask
    call_condition:                     # 调用条件
      interval: 1                       # 每步调用（1=每步, 3=每3步）
      aux_only: false                   # false=主路径, true=辅助路径
      requires: []                      # 前置依赖模块
    priority: 50                        # 调用优先级
    output_to_state: true               # 是否输出到运行时状态
    output_key: encoded_features        # 输出状态key
    output_sink: monitor                # 可选：报告/心跳型返回值的统一消费通道
    offline_only: true                  # 可选：仅 scripts 离线 runner 执行的 stage 标注
```

#### output_sink（可选，P573续 P2）

报告/心跳型方法（`get_summary`/`get_statistics`/`report`/`tick`/`check` 等）的
返回值若无业务 state 消费方，禁止新写逐条消费代码；在条目上声明
`output_sink: monitor`，返回值由
`src/common/L2_0_tools/connectors/aux_report_sink.py` 的 `AuxReportSink`
统一同步消费（注入 monitor 优先 → JSONL 落盘 → `logging` 兜底）。方法实际
返回 `None`（纯内部状态更新）时必须同时写 `output_to_state: false`
（orchestrator 本就不会把 None 写入 state），sink 会以心跳事件记录该次调用。
通道总配置在 call_specs.yaml 顶级保留键 `_sink_config`
（`enabled`/`jsonl`/`path`，默认 `logs/metrics/aux_reports.jsonl`，懒加载）。
不设置 `output_sink` 的条目行为完全不变。

#### offline_only（可选，P573续 P3-B）

离线 runner 专属标注：声明该条目所属 stage 仅由 scripts 离线 runner
（`scripts/config_driven_trainer.py` / `scripts/config_stage_runner.py`）
执行、主引擎不调度（当前仅 `cognitive_post`）。纯审计口径标注，
`RuntimeCallOrchestrator` 的 `CallSpec` 仅解析存储该字段，调度与调用逻辑
零变化（runner 照常执行全部 stage）；静态活性审计将此类条目的悬空产出
单独归类"离线runner"，与主引擎 L5断 分开计数。仅接受 bool，非法值告警后
按 False 处理；不设置时行为完全不变。

### 5.2 call_site 调用时机一览

| call_site | 时机 | 典型用途 |
|-----------|------|---------|
| `encode_pre` | 编码前置 | 感知输入编码 |
| `encode_post` | 编码后置 | 特征后处理 |
| `forward_core` | 核心前向 | 主计算路径 |
| `aux_post` | 辅助后置 | 记忆/奖励等非主路径 |
| `loss_compute` | 损失计算 | 奖励/损失相关 |
| `cognitive_post` | 认知后置 | 认知整合 |

### 5.3 调用规格检查清单

- [ ] `call_method` 在代码中实际存在（如 `forward`/`encode`/`tick`）
- [ ] `call_args` 的 key 与方法签名参数名一致
- [ ] `call_args` 的 value 是运行时状态中存在的 key
- [ ] `interval` 合理（频繁调用的模块设大值以省算力）
- [ ] `requires` 中的前置依赖模块已激活

---

## 六、Step 5: 概念治理（三层联动）

> **何时需要**：新模块与已有模块存在概念重复、概念等价、或概念变体关系时。

### 6.1 第一层：重复逻辑 → 基类下沉

**症状**：新模块与已有模块有大量代码重复。

**处理**：
1. 提取公共逻辑到 L3 基类
2. 在 [foundation_baseclasses.yaml](../configs/foundation_baseclasses.yaml) 注册新基类
3. 两个模块都继承该基类
4. 系统的冲突检测会自动识别同名类，按层级优先级选择权威版本

```python
# L3 基类
class BaseEncoder(BaseModule):
    def __init__(self, input_dim, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim

    def _init_net(self, hidden_dim):
        return nn.Linear(self.input_dim, hidden_dim)

# L4 实现A
class VisionEncoder(BaseEncoder):
    def __init__(self, input_dim=256, hidden_dim=512, **kwargs):
        super().__init__(input_dim, **kwargs)
        self.net = self._init_net(hidden_dim)

# L4 实现B（复用基类逻辑，不再重复）
class AudioEncoder(BaseEncoder):
    def __init__(self, input_dim=128, hidden_dim=256, **kwargs):
        super().__init__(input_dim, **kwargs)
        self.net = self._init_net(hidden_dim)
```

### 6.2 第二层：重复概念 → 概念等价表

**症状**：不同类名实现了同一功能（如 `VisionEncoder` ≡ `VisualEncoder`）。

**处理**：在 [concept_equivalence.yaml](../configs/concept_equivalence.yaml) 中声明等价关系：

```yaml
equivalences:
  my_new_encoder:
    canonical: MyNewEncoder           # 权威类名
    aliases:                           # 所有等价别名
      - MyEncoder
      - NewEncoder
      - OldEncoder
    preferred_path: common.L4_1_models.sensory.my_new_encoder
    note: "新编码器，旧代码中叫 MyEncoder/OldEncoder"
```

**效果**：配置层用任意别名都能找到权威实现，`ConfigIntegrator.get_real_module("MyEncoder")` → 返回正确路径。

### 6.3 第三层：概念变体 → 变体接线表

**症状**：同一概念有多种实现，且它们的 `init_params`/`forward_params`/`requires_modules` 不同。

**处理**：在 [concept_variants.yaml](../configs/concept_variants.yaml) 中声明变体族：

```yaml
variant_families:
  my_new_encoder:
    default: standard                  # 默认变体
    description: "新编码器——不同变体对应不同接线方式"
    variants:
      # 基础版：轻量，无依赖
      standard:
        class_name: MyNewEncoder
        path: common.L4_1_models.sensory.my_new_encoder
        base_class: BaseModule
        status: active
        generation: 1
        wiring:
          init_params: [input_dim, hidden_dim]
          forward_params: [x, mask]
          requires_modules: []
        note: "标准版"

      # 增强版：支持意识状态调节
      enhanced:
        class_name: EnhancedMyNewEncoder
        path: common.L4_1_models.sensory.my_new_encoder_enhanced
        base_class: BaseModule
        status: active
        generation: 2
        wiring:
          init_params: [input_dim, hidden_dim, use_consciousness]
          forward_params: [x, mask, consciousness_state]
          requires_modules: [consciousness_bridge]
        note: "增强版，支持consciousness_state动态调节"

      # 量化版：低功耗
      quantized:
        class_name: QuantizedMyNewEncoder
        path: common.L4_1_models.sensory.my_new_encoder_quantized
        base_class: BaseModule
        status: active
        generation: 3
        wiring:
          init_params: [input_dim, hidden_dim, bits]
          forward_params: [x]
          requires_modules: []
        note: "量化版，适合边缘部署"
```

**效果**：接线规则中用 `variant_family: my_new_encoder` + `variant_name: enhanced` 即可选择对应接线方式，无需硬编码路径。

### 6.4 三层治理决策树

```
新模块与已有模块有关系吗？
    │
    ├─ 没有 ──▶ 跳过概念治理
    │
    ├─ 代码重复 ──▶ L1 基类下沉（提取Base到L3，两边继承）
    │
    ├─ 类名不同但功能相同 ──▶ L2 概念等价表（声明aliases→canonical）
    │
    └─ 同一概念多种实现方式 ──▶ L3 变体接线表（声明variants+wiring）
```

---

## 七、Step 6: 验证激活

### 7.1 验证流程

```bash
# 1. 模块注册验证
python -c "
from common.L1_0_definitions.config.integrator import ConfigIntegrator
ci = ConfigIntegrator.get_instance()
path = ci.get_real_module('my_new_encoder')
print(f'模块路径: {path}')
assert path, '模块未找到!'
"

# 2. Bootstrap dry-run 验证
python -c "
from common.L2_0_tools.connectors.bootstrap_adapter import BootstrapWiringAdapter
adapter = BootstrapWiringAdapter()
result = adapter.wire_all(dry_run=True)
print(f'成功: {result[\"ok_count\"]}, 失败: {result[\"fail_count\"]}')
"

# 3. 变体查询验证（如使用了变体）
python -c "
from common.L1_0_definitions.config.integrator import ConfigIntegrator
ci = ConfigIntegrator.get_instance()
vcfg = ci.get_variant('my_new_encoder', 'standard')
print(f'变体配置: {vcfg}')
assert vcfg, '变体未找到!'
"

# 4. 完整三层治理验证
python tests/test_three_layer_governance.py
```

### 7.2 验证检查清单

- [ ] `get_real_module('模块名')` 返回正确路径
- [ ] `wire_all(dry_run=True)` 无新增失败
- [ ] `wire_all(dry_run=False)` 实例化成功
- [ ] 如有变体：`get_variant('族名', '变体名')` 返回正确配置
- [ ] 如有等价：用别名查询也能找到权威实现
- [ ] 冲突检测无新增冲突
- [ ] `call_specs.yaml` 中声明的 `call_method` 在代码中可调用

---

## 八、完整联动示例：创建一个"稀疏注意力"模块

以实际操作演示全部联动步骤：

### 8.1 Step 1: 写代码

```python
# src/common/L4_1_models/attention/variants/sparse_attention.py <!-- 死路径治理核查 -->
from common.L3_0_base.foundation.base_module import BaseModule
import torch.nn as nn

class SparseAttention(BaseModule):
    """稀疏注意力 — 仅关注top-k个关键位置"""
    def __init__(self, d_model=512, num_heads=8, top_k=64, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.top_k = top_k
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout)

    def forward(self, x, mask=None):
        return self.attn(x, x, x, key_padding_mask=mask)[0]
```

### 8.2 Step 2: 注册身份

```yaml
# configs/module_registry.yaml
modules:
  - module_id: tiandao.sparse_attention
    python_path: common.L4_1_models.attention.variants.sparse_attention
    module_type: component
    description: "稀疏注意力组件"
    aliases: [SparseAttn, TopKAttention]
    layer: 4
```

### 8.3 Step 3: 声明接线

```yaml
# configs/wiring/wiring_rules.yaml
- id: bootstrap_sparse_attention
  source: bootstrap_initiator
  target: sparse_attention
  via: invoke
  priority: 105
  component:
    variant_family: sparse_attention     # 用变体族（见Step 5）
    variant_name: block                  # 选择block变体
    target_attr: "_extension_modules"
    target_key: "sparse_attention"
    init_args:
      d_model: 512
      num_heads: 8
      block_size: 64
    description: "稀疏注意力(block变体)启动初始化"
```

### 8.4 Step 4: 配置调用

```yaml
# configs/wiring/call_specs.yaml
sparse_attention:
  - call_site: forward_core
    call_method: forward
    call_args:
      x: hidden
      mask: attention_mask
    call_condition:
      interval: 1
      aux_only: false
    priority: 55
    output_to_state: true
    output_key: sparse_attn_output
```

### 8.5 Step 5: 概念治理

已有 `BlockSparseAttention`、`SlidingWindowAttention` 等同类实现，属于概念变体：

```yaml
# configs/concept_variants.yaml
variant_families:
  sparse_attention:
    default: block
    description: "稀疏注意力——不同稀疏策略对应不同接线方式"
    variants:
      block:
        class_name: BlockSparseAttention
        path: common.L4_1_models.transformer.variants.sparse_attention
        base_class: BaseModule
        status: active
        generation: 2
        wiring:
          init_params: [d_model, num_heads, block_size]
          forward_params: [x, mask]
          requires_modules: []
        note: "块稀疏，适合中等序列"

      sliding_window:
        class_name: SlidingWindowFourHeadAttention
        path: common.L4_1_models.transformer.variants.sparse_attention
        base_class: BaseModule
        status: active
        generation: 3
        wiring:
          init_params: [d_model, d_k, num_heads, window_size, use_global_token, dropout]
          forward_params: [x, mask]
          requires_modules: []
        note: "滑动窗口，适合长序列"

      topk:
        class_name: SparseAttention
        path: common.L4_1_models.attention.variants.sparse_attention
        base_class: BaseModule
        status: active
        generation: 1
        wiring:
          init_params: [d_model, num_heads, top_k, dropout]
          forward_params: [x, mask]
          requires_modules: []
        note: "Top-K稀疏，通用"
```

同时，如果 `SparseAttn` / `TopKAttention` 是别名：

```yaml
# configs/concept_equivalence.yaml
equivalences:
  sparse_attention:
    canonical: BlockSparseAttention
    aliases: [SparseAttention, SparseAttn, TopKAttention]
    preferred_path: common.L4_1_models.transformer.variants.sparse_attention
    note: "稀疏注意力族，BlockSparseAttention为权威实现"
```

### 8.6 Step 6: 验证

```bash
python -c "
from common.L1_0_definitions.config.integrator import ConfigIntegrator
ci = ConfigIntegrator.get_instance()

# 验证模块解析
print('模块路径:', ci.get_real_module('sparse_attention'))
print('别名解析:', ci.get_real_module('SparseAttn'))

# 验证变体
for v in ['block', 'sliding_window', 'topk']:
    vcfg = ci.get_variant('sparse_attention', v)
    print(f'变体 {v}: {vcfg[\"class_name\"] if vcfg else \"未找到\"}')
"
```

---

## 九、常见错误与纠正

| 错误 | 症状 | 纠正 |
|------|------|------|
| 只写代码不注册 | `get_real_module` 返回 None | 补充 module_registry.yaml |
| 注册了但不接线 | 模块存在但启动时不实例化 | 补充 wiring_rules.yaml bootstrap规则 |
| 接线了但不配置调用 | 模块实例化但运行时不执行 | 补充 call_specs.yaml |
| 方法签名不匹配 | 运行时 `TypeError: unexpected keyword argument` | 检查 call_args 的 key 与方法参数名 |
| 旧路径残留 | `ModuleNotFoundError: No module named 'common.L5_0_core.xxx'` | 用 alias_registry 薄壳映射或更新路径 |
| 重复概念未声明 | 同功能多实现，配置层混乱 | 在 concept_equivalence.yaml 声明等价 |
| 变体未声明 | 无法按接线方式选择不同实现 | 在 concept_variants.yaml 声明变体族 |
| 同名类冲突 | 冲突检测报错 | 按层级优先级选择权威版本，或重命名 |

---

## 九B、死引用防复发规则（2026-08-17 死路径与死引用专项治理）

> 背景：全项目治理发现 464 条配置死路径 + 131 条代码内部死引用 + 169 条文档死引用。
> 根因：**模块/类改名、目录重构、命名空间迁移时未同步所有引用方**。以下规则为强制项。

### 规则 1：改名必须同步引用（类/模块/路径）
- 类名带版本后缀改名（如 `UserIdentity`→`UserIdentityL410`）时，**必须**在源模块保留兼容别名并更新 `__all__`：
  ```python
  # [修复 YYYY-MM-DD 死引用防复发] 类改名保留兼容别名
  UserIdentity = UserIdentityL410
  ```
- 模块/文件移动或目录重构后，**必须**同步更新：配置 `python_path`/`module_id`、代码 import、文档路径。
- **禁止**保留指向空目录的旧命名空间引用（如 `tiandao.*` 顶层包为历史残留，一律用真实落点 `common.*`/`systems.*`）。

### 规则 2：新增/修改模块必须通过可导入验证
- 任何新增或修改的模块路径，改后**必须**能 `importlib.import_module` 成功（含类符号 `getattr`）。
- 配置中新增 `python_path` 必须真实存在；无法立即实现的模块**必须**登记 `_UNAVAILABLE_<名>` 前缀（预期 L8 降级），不得留死路径。

### 规则 3：代码内 import 防死引用
- 模块内 `from .X import` / `from common.X import` 的 X 必须存在；可选能力导入**必须**包 try/except（L8 优雅降级），禁止裸 import 可选模块。
- `if TYPE_CHECKING:` 块内的 import 只用于类型标注（运行时惰性加载），不得用于真实依赖。

### 规则 4：文档路径防死引用
- 文档中引用 `src/...py` 必须真实存在；蓝图/设计预期路径（未实现）必须追加标注：
  `<!-- 历史路径 YYYY-MM-DD 死路径治理核查：无对应实现 -->`（扫描器识别为已登记保留）。
- docstring 中的"用法示例"路径若不存在，视为死引用（扫描器会检出），请用真实路径或标注。

### 规则 5：验证门禁
- 全量验证：`.\.venv\Scripts\python.exe scripts\verify_dead_references.py`（退出码 0=无死引用，1=有死引用）。
- 环境自检门禁（`scripts/test_env.py`）第 [5] 项检查死引用验证报告时效：报告缺失/过期/含死引用会告警。
- 模块/类改名的操作清单：①改代码 → ②同步所有引用 → ③跑 `verify_dead_references.py` → ④主循环装配/冒烟回归。

## 九D、循环导入防复发规则（2026-08-19 装配深处结构风险专项⑨）

> 背景：全库循环导入无系统性审计，曾出现 `_demo ↔ extended` 真实环（ImportError:
> cannot import name from partially initialized module）与 P99 recursion 深层环。
> 以下规则为强制项，配套扫描器 `scripts/verify_circular_imports.py` 已固化为
> `scripts/test_env.py` 第 [6] 项门禁。

### 规则 1：新增/修改模块顶层 import 不得成环
- 模块顶层（函数/类外）的 `import` / `from X import` 构成装配期依赖。
  **禁止**两个模块在顶层互相 import（A 顶层依赖 B 且 B 顶层依赖 A）。
- 违反即导入崩溃（部分初始化 ImportError）或初始化顺序脆弱——改法二选一：
  ① 依赖下移（把环中一方的依赖放到底层模块）；② 改函数/类内懒加载 import
  （运行时才执行，打破环的标准模式）。

### 规则 2：函数/类内 import = 懒加载，是打破环的合法模式
- 函数内 / 类方法内 / 局部作用域的 import 在运行时才执行，不计入装配期依赖环。
- 扫描器 `_is_top_level` 自动豁免这类 import——新建模块时优先用顶层 import，
  仅在确有环风险时用懒加载，并保留一行注释说明打破的是哪个环。

### 规则 3：禁止 .py 与同名包目录共存（死文件遮蔽）
- Python 导入机制：同目录下 `X.py` 与 `X/` 包共存时，**优先加载包目录**，
  `X.py` 永不加载——产生"死文件"，且其内部自导入会制造假环（例：
  `L4_1_models/base/model.py` 2 行自导入死文件被 `model/` 包遮蔽）。
- 迁移代码到同名包后**必须删除**原 `.py`（或登记 deprecated 保留但需在
  文件头注明"被同名包遮蔽，永不加载"），不得同时留两份。

### 规则 4：类型互导用 PEP563 延迟求值登记豁免
- 纯类型模块（dataclass/Enum/注解）互相引用时，双方**必须**声明
  `from __future__ import annotations`（PEP563 延迟求值），并登记到扫描器
  `CIRCULAR_EXEMPT` 豁免表（附理由），经实测 `importlib` 导入通过后才可豁免。
- 未经豁免登记的新环，扫描器退出码 1 拦截（门禁第 [6] 项告警）。

### 规则 5：验证门禁
- 全量验证：`.\.venv\Scripts\python.exe scripts\verify_circular_imports.py`
  （退出码 0=无环或全豁免，1=存在真实环，2=执行错误）。
- 环境自检门禁（`scripts/test_env.py`）第 [6] 项检查循环导入验证报告时效：
  报告缺失/过期（>3 天）/含真实环会告警。
- 新增/改动模块的操作清单：①写代码（顶层 import 不成环）→ ②若构成环按
  规则 1/2/4 处理 → ③跑 `verify_circular_imports.py --quick` → ④门禁冒烟回归。

---

## 九C、世代栈/checkpoint 生命周期规则（2026-08-17 checkpoint 生命周期治理）

> 背景：`data/training_cache/generations/` 混入旧架构世代（StackedModularAttention 256 维）后阻塞 generation 源热切换、污染世代链。以下规则为强制项。

### 规则 1：架构变更必须隔离世代空间
- **禁止**不同架构（d_model/层数/键前缀/模型类）的世代写入同一世代目录——架构变更时**必须**将旧架构世代归档（移入带日期+架构标识的目录，保留快照可逆，不删除），再开新世代。
- 世代快照**必须**可被当前生产架构消费；不能消费的世代视为"残留"而非"资产"。

### 规则 2：世代编号不得跨会话覆盖
- 世代编号来自内存栈 push（跨会话从 1 重新计数）——**禁止**用新会话编号覆盖同名旧文件（gen_001 曾被二次放量训练覆盖，8/15 世代链断裂）。
- 训练循环入栈前**必须**检查磁盘同名世代：若磁盘 `gen_{N:03d}` 已存在且非本次会话产物，先归档旧文件或改用不冲突编号。

### 规则 3：世代加载必须形状兼容过滤
- 热切换/恢复加载世代权重**必须**按形状过滤（复用 `_apply_compatible` 模式）：不匹配键跳过并告警，匹配键加载——禁止裸 `load_state_dict(strict=False)`（任一键形状不匹配即整次失败）。
- 世代栈遍历（最新→更早）命中无可兼容键世代时**必须继续回退**尝试，禁止"第一个非空即 break"。

### 规则 4：热切换消费源登记
- generation 源消费方（`WeightHotSwitcher._apply_generation` 等）加载前检查 `disk_generation_count()`（磁盘口径）；世代文件命名约定 `gen_{N:03d}_{name}_full.pt` / `_delta.pt`，其他命名的备份文件（如 `prod_baseline_*`）不参与世代遍历。

### 规则 5：压缩/训练产物的架构一致性
- 压缩管线（IterativeCompression）的 model_factory 架构**必须**与被压缩权重架构一致（或按目标 state 反推构建同构模型）；strict `load_state_dict` 失败即架构脱节信号，先修对接再压缩，禁止以 L8 降级掩盖配置错误。

---

## 九E、孤岛防复发规则（2026-08-21 孤岛整改执行专项⑥）

> 背景：全项目孤岛审计（`scripts/isolated_component_audit.py`）发现 205 个确凿孤立组件
> （生产零引用+脚本零引用+无配置+无字符串引用），根因=创建时未过查重、只建模块不接线。
> 以下规则为强制项，配套门禁见规则 5。

### 规则 1：新增模块前必过四道查重（查重前置）
- ① **功能映射**：先搜 `configs/` 全配置 + 相关域模块，确认该功能**无已实现模块**（禁重复造轮子）。
- ② **相似概念**：查 `concept_equivalence.yaml` / `concept_variants.yaml`，同概念已有实现→走等价表/变体表/基类下沉，**禁止新建平级文件**。
- ③ **基类归属**：应继承 L3 基类（`foundation_baseclasses.yaml`）而非从零写；与现有模块有公共逻辑→先提取基类。
- ④ **配置注册**：模块必须同步注册（module_registry / @module 注释 / wiring 至少其一），**禁止只建模块不注册**。

### 规则 2：只建模块不接线 = 孤岛，禁止
- 新建模块必须**同时**完成接线：@module 注释（推荐）或 module_registry + wiring_rules + call_specs 联动。
- 无法立即接线的模块**禁止创建文件**；确需占位→登记 `_UNAVAILABLE_` 前缀（L8 降级），不得留"无配置空文件"。

### 规则 3：占位 stub 生命周期
- 临时占位/空壳文件（`pass` 体）**必须**文件头标注 `[占位状态: deprecated]` + 真实实现替代路径；不再需要时**删除**（孤岛零引用可安全删，参照 2026-08-21 第三批删除 25 个 stub）。
- 空壳 diff 衍射（shell→real）走 `configs/common/infra/shell_resolution.yaml`（ShellResolutionManager 自动衍射），但**前提是真实模块存在同名类**；类名不同时直接删除壳（re-export 会 AttributeError）。

### 规则 4：接线/登记后回扫孤岛
- 新模块接线/改名/移动后，**必须**重跑 `scripts/isolated_component_audit.py` 确认未新增确凿孤立。

### 规则 5：验证门禁
- 全量孤岛审计：`.\.venv\Scripts\python.exe scripts\isolated_component_audit.py`（确凿孤立 < 20 为健康）。
- 新增模块操作清单：①四道查重 → ②写代码+接线 → ③可导入验证 → ④重跑孤岛审计无新增 → ⑤门禁冒烟。

### 规则 6：目录形态——深度可用不精简，但禁止单文件概念压扁（2026-08-21 补充）

**6a. 深度可控可用——不精简到病态，也不放任到无界**
- 深度有语义可接受，但**禁止无界加深**：父子目录概念重复必须治理（实测 2026-08-21：`world_model/component_set/physics/freq/pinn/world/physics/freq/physics_freq_pinn.py` 深 12 层且 freq 重复两次 = 历史副作用"深层嵌套"活例）；单模块目录深度建议封顶（**目录 ≤5 层**，不含文件名；再深须论证语义必要性）。
- **深路径不是丢失根因，迁移不登记才是**：2026-07 三才四层迁移 lost **786 条**引用（[LOST_LOGIC_INVENTORY.md](../archive/problems_20260704_0716/LOST_LOGIC_INVENTORY.md)）+ 后续 **140 真消失模块**（IMPORT_HEALTH 登记），是"衍射机械迁移 + 未登记"造成，不是深度本身。**防丢失三件套**：①迁移登记（`name_migration_map` 衍射映射）②失效登记（`report_lost_modules` 真消失清单）③门禁扫描（`verify_dead_references` 每次迁移后必跑）。
- **用户双约束平衡**：既不想目录太深（真实吃过"迁移丢文件"的亏）、也不想压扁单文件分不清——深度到"语义完整"即止，剩余差异靠**配置登记 + 统一 __init__.py 导出**表达，不靠更深路径；文件名只承载概念名，类别/版本进目录与登记，不进文件名。

**6b. 禁止概念压扁单文件（切开平铺）**
- 本应是一组相关文件/文件夹的多个概念（类/模块），**禁止**压缩进同一个单文件形成"大杂烩"（>500 行或多概念同文件）——太长易修错修坏，坏了就整文件不可用。
- 治理方式＝**切开平铺 + 统一导出**：
  1. 每个独立概念拆为独立文件（或子包内文件）；
  2. 概念所在目录放 `__init__.py` **统一 re-export** 所有概念（参照 `transformer/variants/__init__.py` 既有模式）；
  3. 外部导入**一律走包入口**（`from ...variants import X`），禁止跨文件深路径直取单文件内部符号——统一出口后，内部文件怎么拆、怎么改都不影响调用方。
- 新增模块若含 >1 个独立概念（类），**必须**拆独立文件/子包；已有"单文件多概念"文件在接线/重构时按概念拆分（登记候选清单，不强制一次性拆完零引用文件）。
- 参照 2026-08-21 实测：全 src 大文件 238 个（核心在用为主，不拆）+ 孤岛单文件多概念 58 个（登记接线时拆分候选）。

**6c. 模块迭代/补丁放置（新代版本前延伸）**
- 新一代/优化版**放主模块旁的 `variants/` 文件夹**（项目既有迭代模式，实测 60 个变体文件：`transformer/variants/rope.py`、`attention/variants/fourhead.py` 等）——不是"旁边单放一个补丁文件"，而是**建 variants/ 文件夹成族存放**。
- 新代版本在 `@module` 注释 / `concept_variants.yaml` 中声明 `generation: N+1` 前延伸；接线规则选新代变体，旧代**原地保留向后兼容不删除**（已接线旧代继续可用）。
- 旧代不再使用 = "坏掉的树枝"：登记 `status: deprecated`（不接新线、不进新世代链），由接线方显式选择新代变体，**禁止静默删旧文件**（防死引用，见九B 规则1）。
- 世代字段与 checkpoint 生命周期联动：见九C 规则（架构变更隔离世代空间、世代编号不跨会话覆盖、世代加载形状兼容过滤）。
- **variants/ 为补丁区＝唯一子层，区内平级**：variants/ 内所有变体/补丁文件**互相平级**平铺（与区内源变体文件同级，靠 `generation`/`status` 区分正确版本）；未迭代组件留在原系统文件夹原位不动；**禁止 variants/ 内再建任何子文件夹**（`variants/variants/`、`patches/`、`v2/` 一律禁止）。
- **补丁不建独立配置文件**：补丁登记复用 `concept_variants.yaml`（variant_family/variant_name/status/generation），**接线时才登记**（不预登记，未接线补丁=孤立由孤岛审计标出）；失效补丁=改 `status: deprecated`（"哪些补丁失效"由登记回答，不靠猜测）；避免配置文件爆炸与失效补丁留死配置。

**6d. 正确版本判定——由配置登记决定，不由路径/文件位置决定**
- 路径延伸后，"哪个是正确的"**禁止靠目录结构/文件位置猜测**（遍历目录猜版本 = 启动时猜、易错且不可审计）；**必须靠配置登记**：`concept_variants.yaml` / `@module` 注释中的 `variant_family` + `variant_name` + `status` + `generation`。
- **判定规则**：同一 `variant_family` 内，`status: active` 的变体为候选，其中 `generation` 最大者 = **当前正确版本**；`status: deprecated` 一律不参与选择（永不自动选中，不影响系统）。接线方必须显式 `variant_name`，未填走 `default` 兜底。
- **禁止迭代套娃文件夹**：模块迭代**不得**把模块再包一层文件夹（v1 → v1/iter2 → v1/iter2/iter3…无限延伸）——迭代一律**平级**放主模块旁 `variants/` 文件夹加新文件 + 登记新 generation；套娃延伸会丧失正确版本判定能力（正确性只能靠登记，不能靠路径深度）。实测 2026-08-21：全 src 无 `variants/variants` 嵌套，无套娃案例，禁止创造首个。

---

## 十、联动文件速查表

| 配置文件 | 路径 | 何时改 | 加载时机 |
|---------|------|--------|---------|
| module_registry.yaml | `configs/model/module_registry/_index.yaml` | 每次新建模块 | module_id.py 导入时 |
| wiring_rules.yaml | `configs/model/wiring/wiring_rules.yaml` | 每次新建模块 | BootstrapWiringAdapter 初始化时 |
| call_specs.yaml | `configs/model/wiring/call_specs.yaml` | 模块需运行时调用时 | RuntimeCallOrchestrator 初始化时 |
| alias_registry.yaml | `configs/common/registries/alias_registry.yaml` | 有别名/路径迁移时 | PipelineValidator 加载时 |
| concept_equivalence.yaml | `configs/common/registries/concept_equivalence.yaml` | 有概念等价时 | ConfigIntegrator 初始化时 |
| concept_variants.yaml | `configs/common/registries/concept_variants.yaml` | 有变体接线时 | ConfigIntegrator 初始化时 |
| foundation_baseclasses.yaml | `configs/systems/architecture/foundation_baseclasses.yaml` | 新建基类时 | list_foundation_baseclasses.py 加载时 |
| path_registry.yaml | `configs/common/path/path_registry.yaml` | 需稳定逻辑名映射时 | 路径解析器加载时 |
| wiring_groups.yaml | `configs/model/wiring/wiring_groups.yaml` | 模块属于功能组时 | group_loader 加载时 |
| auto_scan.yaml | `configs/systems/architecture/auto_scan.yaml` | 调整自动扫描范围时 | ConfigIntegrator 扫描时 |

---

## 十一、版本记录

| 版本 | 日期 | 更新内容 |
|------|------|---------|
| v2.2.6 | 2026-08-21 | 九E 规则 6c 明确补丁配置登记：补丁不建独立配置文件，复用 concept_variants.yaml，接线时才登记，失效=status: deprecated 由登记回答（避免配置爆炸+失效补丁死配置） |
| v2.2.5 | 2026-08-21 | 九E 规则 6a 修正（用户"不想目录太深"平衡）：深度可控可用——目录≤5 层封顶+父子概念不重复；深路径非丢失根因，迁移不登记才是（786 lost/140 真消失实证），防丢失三件套=迁移登记+失效登记+门禁扫描；文件名只承载概念名 |
| v2.2.4 | 2026-08-21 | 九E 规则 6c 明确补丁平级放置：variants/ 为补丁区=唯一子层，区内变体/补丁文件互相平级，未迭代组件留原位，禁止 variants/ 内再建任何子文件夹 |
| v2.2.3 | 2026-08-21 | 九E 规则 6 新增 6d 正确版本判定：正确性由配置登记（status: active + generation 最大）决定，不由路径/文件位置决定；禁止迭代套娃文件夹（v1→iter2→iter3 无限延伸），迭代一律平级 variants/ 加新文件 |
| v2.2.2 | 2026-08-21 | 九E 规则 6 细化（用户明确治理方式）：6a 深路径可用；6b 单文件>500行"切开平铺+统一 __init__.py 导出"，外部一律走包入口；6c 模块迭代补丁放主模块旁 variants/ 文件夹成族（实测 60 个变体文件），新代 generation 前延伸、旧代原地保留 deprecated 不静默删 |
| v2.2.1 | 2026-08-21 | 九E 新增规则 6 目录形态（用户修正治理方向）：深度可用不精简，但禁止单文件概念压扁（多概念 >500 行须拆分）；参照实测全 src 大文件 238 个（核心不拆）+ 孤岛单文件多概念 58 个（接线时拆分候选） |
| v2.2.0 | 2026-08-21 | 新增九E 孤岛防复发规则（孤岛整改执行专项⑥）：新增模块前四道查重前置 + 只建不接=孤岛禁止 + 占位 stub 生命周期 + 接线后回扫 + 孤岛审计门禁 |
| v2.1.0 | 2026-08-19 | 新增九D 循环导入防复发规则（装配深处结构风险专项⑨）：顶层 import 禁环/懒加载合法模式/死文件遮蔽禁令/PEP563 豁免登记/门禁验证 |
| v2.0.0 | 2026-07-23 | 新增 @module 注释标记驱动模式：在类 docstring 中声明元信息，启动时自动扫描同步到 module_id/别名/等价表/变体表，金字塔重构只需改代码+注释 |
| v1.0.0 | 2026-07-23 | 初始版本，整合模块创建全链路联动规则，包含三层治理（等价表+变体表+冲突检测）的联动说明 |
