# 配置驱动架构规范 — 全局注册表 + 编制器 + 路径约束

> **文档版本**：v2.1.0
> **更新日期**：2026-07-14
> **文档状态**：已批准（需与全脑模型新规范对齐）
> **维护者**：天道系统架构组
> **关联规范**：
> - [DOCUMENTATION_STANDARDS.md](DOCUMENTATION_STANDARDS.md)
> - [CONFIG_LINKAGE_CLOSURE_PLAN.md](CONFIG_LINKAGE_CLOSURE_PLAN.md) — 配置联动闭环专项方案（注册·接线·编排·调用·服务五层贯通）
> **权威架构**：[WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md](./WHOLE_BRAIN_COGNITIVE_CONSCIOUSNESS_ARCHITECTURE.md) — 全脑认知意识模型架构规范

> 📌 **v2.1 更新说明**：配置驱动架构仍然是系统的核心设计原则。
> 📌 **v2.2 更新说明（2026-07-28）**：新增配置联动闭环规范，详见 [CONFIG_LINKAGE_CLOSURE_PLAN.md](CONFIG_LINKAGE_CLOSURE_PLAN.md)。
> 模型层的装配配置权威文件为 `configs/model/cognitive/cognitive_matrix_assembly.yaml`，
> 系统层的编排配置权威文件为 `configs/services/round_table.yaml` + `configs/systems/c4_systems.yaml`。
> 本文档的配置层级描述需逐步更新以对齐全脑一体的新架构。

---

## 一、概述

天道系统 v2.0 完成了三层配置驱动重构：全局主配置文件 (`tiandao_system.json`) 集中引用全部子配置文件，统一训练编制器 (`unified_training.yaml`) 消除训练孤岛，路径规范强制所有路径使用 `data/` 前缀。

> ⚠️ v2.1→v3.0 修正：旧版引用的 `orchestrator_registry.json` 已废弃（[tiandao_system.json 归档说明](CONFIG_SYSTEM.md)），其组件条目并入 `configs/services/training/unified/unified_training.yaml` 的 `components:` 列表。

### 1.1 配置层级

```
configs/tiandao_system.json          ← 全局主配置 (唯一入口)
├── imports: 30个子配置文件引用 (pipelines/resources 为嵌套对象)
│   ├── module_integration.yaml      ← 模块集成 (43个子文件叠加)
│   ├── weight_registry.yaml         ← 权重/参数/数据注册表
│   ├── attention.yaml               ← 注意力多头配置
│   ├── training_core → unified_training.yaml ← 统一训练参数配置
│   ├── assembly: cognitive_matrix_assembly.yaml ← 模型装配权威
│   ├── path_registry.yaml           ← 路径权威定义
│   └── ... (30+更多)
├── components: 45个组件按7个Tier分组
├── optimizer: 全局 + per-component 优化器配置
├── scheduler: LR调度器配置
├── bridges: 跨Tier通信桥接
└── paths/security/training/monitor/benchmarks/plugins/extensions
```

### 1.2 核心原则

1. **tiandao_system.json 是唯一入口** — 任何配置变更优先改此文件/子引用文件
2. **JSON 驱动组件注册** — 添加新组件不改代码，只在 components 区追加条目
3. **enabled 开关控制** — 禁用/启用模块通过 `enabled: true/false`，不改代码
4. **路径必须 data/ 前缀** — 禁止裸名路径，详见第五章

---

## 二、tiandao_system.json — 全局主配置

### 2.1 文件结构

**文件**：[configs/tiandao_system.json](../configs/tiandao_system.json)

```json
{
  "imports": {
    "module_integration": "configs/systems/integration/module_integration.yaml",
    "weight_registry": "configs/common/weights/weight_registry.yaml",
    "attention_config": "configs/attention.yaml",
    "training_core": "configs/services/training/unified/unified_training.yaml"
  },
  "components": {
    "tier1_perception": { "vision_encoder": {...}, "audio_encoder": {...} },
    "tier2_core": { "tiandao_core_model": {...}, "align_fc": {...} },
    "tier3_verification": { "triple_line_verification": {...} },
    "tier4_consciousness": { "hilbert_consciousness_space": {...} },
    "tier5_knowledge": { "knowledge_graph": {...} },
    "tier6_extended": { "moe": {"enabled": false}, "spiking_cnn": {"enabled": false} },
    "tier_orchestrator": { "unified_training_orchestrator": {...} }
  },
  "bridges": {
    "cognitive_to_lstm": { "source": "tier4....", "target": "tier2....", "method": "..." }
  }
}
```

### 2.2 加载方式

```python
# ✅ 正确 — 通过权威 PROJECT_ROOT 读取全局主配置
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
import json

cfg_path = PROJECT_ROOT / "configs" / "tiandao_system.json"
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

# 子配置引用（imports 段）：training → configs/unified_training.yaml
imports = cfg.get("imports", {})          # {training, assembly, ...}
training_cfg = cfg.get("training", {})

# 部署参数（runtime.deployment_tier 等）
params = cfg.get("runtime", {})           # {"deployment_tier": "..."}

# 组件启用状态（components 段，按 tier 分组的嵌套字典）
components = cfg.get("components", {})
```

> ⚠️ v3.0 修正：旧版 `tiandao.L5_0_core.system_config_loader`（`load_system_config` / `create_orchestrator_from_system_config`）已随 `tiandao.*` 前缀架构废弃移除，项目内无该模块/函数（仅 `scripts/_legacy/` 残留清单）。正确的加载方式为上方 `PROJECT_ROOT` + `json.load` 直接读取，或经 [`ConfigManager`](CONFIG_SYSTEM.md)（`common.L1_0_definitions.config.manager`）统一加载 YAML 配置。

### 2.3 新增组件规范

添加新模块只需在 `components` 区追加条目，不改代码：

```json
{
  "components": {
    "tier6_extended": {
      "my_new_module": {
        "enabled": false,
        "class": "tiandao.path.to.NewModule",
        "init_kwargs": { "dim": 256 }
      }
    }
  }
}
```

---

## 三、OrchestratorRegistry — 训练编制器配置

### 3.1 配置文件

**文件**：[configs/unified_training.yaml](../configs/unified_training.yaml)

> ⚠️ v2.0→v3.0 修正：旧版引用的 `configs/orchestrator_registry.json` 已废弃（[tiandao_system.json 归档说明](./CONFIG_SYSTEM.md)），组件条目已并入 `configs/services/training/unified/unified_training.yaml` 的 `components:` 列表。

唯一决定哪些组件参与统一训练。每个条目定义：`name`、`_class`（Python导入路径）、`lr_scale`（学习率倍率）、`priority`（参数组顺序）、`enabled`、`init_kwargs`。

### 3.2 与训练管道的关系

```
tiandao_system.json                 unified_training.yaml
     │                                      │
     └─────── 驱动 ────────→  UnifiedTrainingOrchestrator
                                      │
                            TrainerRegistry (注册表)
                              │
                              ├── model (priority=10, lr=1e-3)
                              ├── vision_proj (priority=21, lr=5e-4)
                              ├── align_fc (priority=31, lr=5e-4)
                              └── fusion_weight (priority=32, lr=1e-2)
                                      │
                              collect_param_groups()
                                      │
                              AdamW([model_params, vision_params, ...])
                                      │
                              unified_system.pt (所有组件一份文件)
```

---

## 四、WeightRegistry — 权重/参数注册表

### 4.1 配置文件（路径已修正 v2.0）

**文件**：[configs/weight_registry.yaml](../configs/weight_registry.yaml)

```yaml
global:
  weights_root: "data/weights"
  params_root: "data/params"
  data_root: "data"
  checkpoints_root: "data/checkpoints"    # ← v2.0 修正: 原为裸名 "checkpoints"

models:
  yolo:
    search_paths:
      - "."
      - "${weights_root}"                  # ← v2.0 修正: 删除裸名 "weights"
```

### 4.2 各模块使用模式（必须遵守）

```python
# ✅ 正确 — 使用注册表解析
from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
wr = WeightRegistry()
path = wr.resolve_model("yolo")

# ❌ 禁止 — 硬编码路径
path = "weights/yolov8n.pt"       # 裸名, 无 data/ 前缀
path = "checkpoints/best.pt"      # 裸名, 无 data/ 前缀
```

---

## 五、路径规范（强制执行）

### 5.1 规则

| 规则 | 正确 | 错误 |
|------|------|------|
| 权重目录 | `data/weights` | `weights`、`weight` |
| 检查点目录 | `data/checkpoints` | `checkpoints`（裸名） |
| 参数目录 | `data/params` | `params` |
| 导出目录 | `data/exports` | `exports` |
| 模型目录 | `data/models` | `models`（裸名） |
| 快照目录 | `data/weight_snapshots` | `weight/snapshots` |
| 日志目录 | `logs` | ✅（唯一例外，历史遗留） |

### 5.2 路径解析工具

```python
# ✅ 使用 path_constants 权威常量
from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR, CHECKPOINTS_DIR
path = WEIGHTS_DIR / "best.pt"           # → data/weights/best.pt
path = CHECKPOINTS_DIR / "latest.pt"     # → data/checkpoints/latest.pt

# ✅ 使用 resolve_rel 动态解析
from common.L1_0_definitions.constants.path_constants import resolve_rel
path = resolve_rel("weight_snapshots")   # → data/weight_snapshots
```

### 5.3 配置文件中路径格式

所有配置文件中的路径必须以 `data/` 为前缀：

```yaml
# ✅ system_config.yaml
paths:
  weights: "data/weights"
  checkpoints: "data/checkpoints"
  exports: "data/exports"

# ❌ 禁止
paths:
  checkpoints: "checkpoints"       # 裸名 → 根目录污染
  exports: "exports"                # 裸名 → 根目录污染
```

---

## 六、训练编制反孤岛规则

### 6.1 规则

**自 v2.0 起，任何模块不得自行创建 optimizer 或独立训练循环。**

必须通过 `UnifiedTrainingOrchestrator` 注册并参与统一训练：

```python
# ✅ 正确 — 注册到编制器
orch = create_unified_orchestrator(config_path="configs/services/training/unified/unified_training.yaml")
orch.register("my_module", my_module, lr=1e-3, priority=50)
orch.build_optimizer()

# ❌ 禁止 — 自行创建独立训练器
optimizer = AdamW(my_module.parameters())
for epoch in range(epochs):         # 孤岛
    loss.backward()
    optimizer.step()
```

### 6.2 统一 Checkpoint

所有训练状态保存到单一文件：

```python
orch.save_checkpoint(str(CHECKPOINTS_DIR / "unified_system.pt"))
# 包含: component_state_dicts + optimizer_state_dict + scheduler_state_dict
```

---

## 七、编排器硬编码问题与 invoke 契约优化（2026-07-08）

### 7.1 问题：接线 ≠ 编排，配置驱动只做到一半

排查 `whole_brain` 认知流水线时发现"配置驱动"存在一处根本缺口——**接线（wiring）与编排（orchestration）是两个层次，前者配置驱动，后者曾是硬编码**：

| 层次 | 职责 | 优化前 | 证据 |
|------|------|:---:|------|
| 组件注册（谁存在） | `load_from_yaml` 读 class_path/class_name | ✅ 配置驱动 | registry.py |
| 动态激活（谁开关） | `initialize(mode)` 读 dynamic_activation | ✅ 配置驱动 | dynamic.py |
| 阶段顺序（谁先后） | `run_information_flow` 读 serial_stages | ✅ 配置驱动 | dynamic.py |
| **阶段内调用（怎么调）** | 调哪个组件、哪个方法、数据走哪个键 | ❌ **硬编码** | `_run_output_stage` 里 `for lang_key in ("...","...")` |
| **核心创建（用哪个模型）** | matrix_core 类与参数 | ❌ **硬编码** | `awaken()` 里 `from ... import CognitiveMatrixCore` |

**后果**：yaml 声明了 `hermes_transformer` 在语言区，但编排器的 `_run_output_stage` 里根本没有这个名字 → 它永远不会被调到。即"接线圈画对了，但编排器没按图跑"。这是"71 个注册算法只有 5 个真正在跑"的直接原因。

### 7.2 优化：yaml `invoke` 调用契约

给组件新增 `invoke` 字段，把"在哪个阶段、调哪个方法、输入取哪个键、结果写哪个键"全部声明进 yaml：

```yaml
language_system:
  components:
    - name: language_cognition_bridge
      class_path: ...
      class_name: LanguageCognitionBridge
      invoke:                          # ← 调用契约（新增）
        stage: output                  # 在 output 阶段被调用
        method: generate               # 调用 .generate()
        input_key: state               # 输入取整个 state（或某个具体键）
        output_key: language_output    # 结果写回 state["language_output"]
```

编排器改为**通用循环**（`DynamicBrainAssembler._run_configured_invokes`），代码里不再含任何组件名/方法名：

```python
def _run_configured_invokes(self, stage_name, instances, state):
    for c in self._reg.list_invoke_by_stage(stage_name):   # ← 读 yaml 契约
        arg = state if c["input_key"] == "state" else state.get(c["input_key"])
        result = invoke_component(instances, c["name"], c["method"], args=[arg])
        if result["ok"] and c["output_key"]:
            state[c["output_key"]] = result["result"]      # ← 按 yaml 写回
```

核心创建也改为配置驱动（`BrainSoul._build_core_from_config`）：从 `registry.get_matrix_core_config()` 读 `class_path`/`class_name`/`default_config`，用 `importlib` 动态创建，失败回退默认。

### 7.3 成效与残留

- ✅ `_run_output_stage` / `_run_feedback_stage` / `_run_sensory_stage` 硬编码组件名/方法名全部移除，改为读 yaml invoke 契约
- ✅ `awaken()` 核心创建从硬编码 import 改为配置驱动 + 安全回退
- ✅ 验证：invoke 契约正确加载（sensory/output/feedback 各 2 个），think() 11 阶段跑通，越级导入 0/0/0，verify_integration ALL PASSED，_test_brain_assembly 8/10（2 个 FAIL 为既有 modeling 兼容层旧模块问题，与本次无关）
- 📋 **残留硬编码（已登记，未处理）**：阶段名→处理函数的分派仍是 `if stage=="output"` 一长串（层次2）。新增 yaml 阶段仍需回代码加分支。彻底配置驱动需把这个 if/elif 也改成"阶段名→handler"的注册表映射。

### 7.3.1 残留清除（2026-07-08，v2.1.1）

7.3 节登记的最后一处残留 —— `run_information_flow` 里 `if stage=="output" elif ...` 长串分派 —— 已在 [dynamic.py](../src/whole_brain/assembler/dynamic.py) 里彻底清除。

**改造点**：
1. 新增 `DynamicBrainAssembler._stage_handlers()` 返回 `{stage_name: handler_method}` 注册表映射；仅登记与算法强耦合的 6 个专用 handler（encoding/fusion/matrix_core/amygdala/cerebellum/sleep）。
2. `run_information_flow` 主循环由长 `if/elif` 改为单次字典查表：
   ```python
   handler = self._stage_handlers().get(stage_name)
   if handler is not None:
       stage_output.update(handler(stage_instances, state))
   else:
       # 未登记专用 handler 的阶段自动 fallback 到通用 invoke 循环
       generic = self._run_configured_invokes(stage_name, stage_instances, state)
       ...
   ```
3. 纯通用 invoke 的 5 个阶段（sensory_input/association/decision/output/feedback）不再登记到 `_stage_handlers`，全部由 fallback 承担；对应的薄壳方法保留仅为向后兼容外部直接调用。

**新增 yaml stage 的成本从"改 .py + 改 yaml"降为"仅改 yaml"**：
- 若新 stage 只需按 invoke 契约调组件 → 只在 yaml 里给组件加 `invoke.stage=<新stage名>`，dynamic.py 零改动
- 若新 stage 需要专用算法逻辑 → 写一个 handler + 在 `_stage_handlers()` 表加一行

**验证方式**：
```bash
python -m pytest tests/test_brain_assembly.py -v  # 应保持 8/10 通过（与 v2.1.0 一致）
```

### 7.4 原则强化

**"禁止硬编码组件"（本文档 1.2 节）不仅指注册，更包括调用。** 判定标准升级为：改一个组件的调用方式（换方法、换数据流、换阶段），应当只改 yaml，不改任何 `.py`。

---

## 八、变更历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v2.1.1 | 2026-07-08 | 清除 §7.3 登记的最后残留：`run_information_flow` 中 `if/elif` 阶段分派长串改为 `_stage_handlers()` 注册表映射；新增 yaml stage 不再需要回代码加分支 |
| v2.1.0 | 2026-07-08 | 新增第七章：编排器硬编码问题与 invoke 调用契约优化；ComponentInfo 增 invoke 字段；_run_output/feedback/sensory 阶段与 awaken 核心创建全部配置驱动化 |
| v2.0.0 | 2026-06-14 | 新增 tiandao_system.json 主配置; orchestrator_registry 反孤岛规则; 路径规范 data/ 前缀; 删除裸名路径 |
| v1.0.0 | 2026-06-05 | 初始版本 — weight_registry + api_registry + module_integration 三表配置 |
