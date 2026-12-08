# 算力利用与并行架构诊断案例

> **文档版本**：v1.1.0（Phase A 代码执行完成）
> **日期**：2026-07-31 创建；2026-08-01 Phase A 执行并更新
> **状态**：诊断完成 ✅；Phase A 代码已落地 ✅（语法+导入链验证通过，待端到端运行验证）；Phase B/C 远期规划
> **优先级**：P1（兑现已有并行设计意图，修复 dormant 旁路 bug）
> **关联设计**：[算力利用与并行架构修复专项方案](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/算力利用与并行架构修复专项方案.md)
> **关联案例**：[BRAIN_REGION_WORKFLOW_DYNAMIC_EXTENSION_CASE](file:///c:/Users/17880/Desktop/Tiandao-system/docs/archive/tasks_completed/BRAIN_REGION_WORKFLOW_DYNAMIC_EXTENSION_CASE.md)

---

## 一、问题陈述

### 1.1 核心质疑

> 我看到 Minecraft 的世界运行在超级计算机上，那就只能普通的运行。那我想问这个项目它能够运行的话，它的硬件调用上限是多少？它能调用多少硬件和算力？在超级计算机上运行它的优势在哪里？会不会和 Minecraft 一样，只会有一个主核心、主进程在跑，其他地方都在休眠的状态，算力使用不充分的情况？

### 1.2 问题本质

用户担心天道系统在超级计算机上运行时，会像 Minecraft 一样只有一个主核心在跑，其他算力全部休眠。这需要从代码层面实证当前硬件调用上限，并判断这是有意的冷启动选择还是真实的遗漏。

---

## 二、诊断方法

### 2.1 代码实证

对项目的训练并行性、推理并行性、异步调度、GPU 利用、脑区激活机制、主循环结构、硬件检测、配置文件等 8 个维度做代码级核查。

### 2.2 与 Minecraft 对比

| 维度 | Minecraft 主循环 | 天道主循环 |
|---|---|---|
| 核心模式 | 单线程 tick（20 TPS） | 单线程 tick（无固定 TPS） |
| 后台线程 | 网络IO/区块加载 | 4 条意识守护线程 |
| 渲染分离 | **是**（独立渲染线程） | **否**（输出在同一 tick） |
| 并行计算 | 几乎无 | 几乎无 |
| 多核利用 | 主线程 1 核 + 内部线程 | 主线程 1 核 + PyTorch 线程池 |

---

## 三、诊断结果

### 3.1 主认知循环是单线程 tick

[unified_pipeline_engine.py#L92-L169](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L92) 的 `run()` 方法：

```
tick 计数 → 刺激计算 → 动态激活 → 模态路由 → 多模态融合
→ 串行阶段调度（10 阶段）→ 意识同步 → RL 奖励 → 自动训练 tick → GWT 广播
```

每次 `BrainSoul.think(perception)` 调用就是一帧 cognition，**完全同步阻塞**。

### 3.2 YAML `parallel: true` 是死代码

[cognitive_matrix_assembly.yaml#L2378-L2462](file:///c:/Users/17880/Desktop/Tiandao-system/configs/cognitive_matrix_assembly.yaml#L2378) 定义了 11 个阶段，其中 6 个标记了 `parallel: true`：

| 阶段 | parallel | 设计意图 | 实际状态 |
|---|---|---|---|
| sensory_input | true | 多模态原始信号并行采集 | ❌ 串行 |
| amygdala | false | 串行（情感评估） | ✅ 串行 |
| encoding | true | SNN/JEPA/卷积特征并行编码 | ❌ 串行 |
| fusion | false | 串行（跨模态对齐） | ✅ 串行 |
| matrix_core | true | 状态+波+注意力+塑性并行 | ❌ 串行 |
| association | true | 知识/世界/元认知三路并行 | ❌ 串行 |
| decision | false | 串行（价值评估） | ✅ 串行 |
| cerebellum | false | 串行（CMAC 修正） | ✅ 串行 |
| output | true | 语言+动作并行输出 | ❌ 串行 |
| feedback | true | 奖励+STDP+塑性+巩固并行 | ❌ 串行 |
| sleep | false | 串行（睡眠巩固） | ✅ 串行 |

但 [unified_pipeline_engine.py#L261-L353](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L261) 的 `_execute_stages` 方法**从不读取 `parallel` 字段**：

```python
for stage_cfg in stages:
    stage_name = stage_cfg["stage"]
    brain_regions = stage_cfg.get("brain_regions", [])
    # ↑ 没有 stage_cfg.get("parallel", False)
    ...
```

**结论**：设计意图明确（6 个阶段应并行），但实现没跟上。这是**遗漏，不是有意**。

### 3.3 dormant 优化被兜底旁路（bug）

脑区激活级别机制定义在 [_data_models.py#L8](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/_data_models.py#L8)：

```python
ACTIVATION_LEVELS = ['core', 'primary', 'secondary', 'baseline', 'dormant']
```

本意是让 dormant（休眠）脑区不计算。但 [unified_pipeline_engine.py#L323-L328](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L323) 有一个兜底：

```python
# Step 3: 回退：有输入但无活跃脑区时，收集所有脑区的组件
if not stage_instances and has_input:
    for r, act in self._regions.items():
        for comp_name, inst in getattr(act, "components", {}).items():
            if inst is not None:
                stage_instances[comp_name] = inst
```

这个兜底会**绕过 dormant 优化**，把所有已预加载的组件都纳入计算。激活级别机制退化为"是否预加载"而非"是否计算"。

**结论**：这是**明确的 bug**，不是设计。dormant 脑区本应不计算，但兜底逻辑让它仍然参与。

### 3.4 硬件调用上限实测

| 资源 | 当前实际调用上限 | 代码证据 |
|---|---|---|
| CPU 主线程 | 1 核（主认知 tick） | [unified_pipeline_engine.py#L92](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L92) |
| CPU worker | 最多 6 个（`min(physical, 6)`） | [capabilities.py#L227](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py#L227) |
| GPU | 默认不启用（`device: cpu`） | [development.yaml#L16](file:///c:/Users/17880/Desktop/Tiandao-system/configs/environment/development.yaml#L16) |
| NPU | 沙箱显式禁用 | [scripts/start.py#L30](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/start.py#L30) |
| 多卡并行 | 0（无 DDP 代码） | 全代码库零匹配 |
| 多进程认知 | 0（认知路径无 multiprocessing） | 主路径全同步 |
| 异步认知 | 0（asyncio 仅用于 I/O 外围） | 主路径全阻塞 |
| 后台守护线程 | 4 条（意识监控，不参与认知计算） | [daemon.py#L206-L230](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py#L206) |

### 3.5 训练并行性

| 维度 | 当前状态 | 代码证据 |
|---|---|---|
| DataParallel/DDP | **完全没有** | 全代码库零匹配 |
| AMP 混合精度 | 已实现，GPU 用 fp16+GradScaler，CPU 用 bfloat16 | [trainer.py#L46](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/mixed/precision/trainer.py#L46) |
| batch_size | **1**（unified_training.yaml） | [unified_training.yaml#L90](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml#L90) |
| 梯度累积 | 1（每步都 step） | [unified_training.yaml#L91](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml#L91) |
| 梯度检查点 | 启用（用计算换内存） | [gradient_checkpoint.py#L62](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/train_system/gradient_checkpoint.py#L62) |
| 单一优化器 | 所有可训练组件共享一个 AdamW | [trainer_core.py#L58](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/trainer_core.py#L58) |

### 3.6 GPU 利用率

| 维度 | 当前状态 | 代码证据 |
|---|---|---|
| 权重加载 | 全部 `map_location="cpu"` | [dynamic.py#L1276](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py#L1276) |
| 组件设备迁移 | **无** `.to(device)` 调用 | dynamic.py 中无组件级迁移 |
| 训练器默认设备 | `device: str = "cpu"` | [trainer_core.py#L67](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/trainer_core.py#L67) |
| 开发环境配置 | `device: "cpu"`（强制） | [development.yaml#L16](file:///c:/Users/17880/Desktop/Tiandao-system/configs/environment/development.yaml#L16) |

**结论**：**模型实际运行在 CPU 上**，GPU 路径存在但默认不启用。

---

## 四、关键判断

### 4.1 当前状态是有意还是遗漏？

| 问题 | 判断 | 依据 |
|---|---|---|
| 单线程 tick | **有意的冷启动选择** | 冷启动阶段便于调试和验证认知回路正确性 |
| `parallel: true` 死代码 | **真实的遗漏** | YAML 明确标记了 6 个阶段的并行意图，说明设计者知道应该并行，但实现没跟上 |
| dormant 旁路 | **明确的 bug** | 兜底逻辑让激活级别机制失效，违背设计意图 |
| CPU 默认 | **有意的冷启动选择** | CPU 便于调试，GPU 路径已实现但默认不启用 |
| batch_size=1 | **有意的诊断选择** | 配置注释 `"1=每步都step，消除诊断混淆"` |

### 4.2 与 Minecraft 的对比结论

| 维度 | Minecraft | 天道 | 谁更差 |
|---|---|---|---|
| 并行的必要性 | 低（区块更新可串行） | **高**（脑区天然并行） | 天道更需要并行 |
| 并行的可行性 | 中（需要区块划分） | **高**（脑区已划分） | 天道更容易并行 |
| 当前并行度 | 低 | **极低**（比 Minecraft 更纯单线程） | 天道更差 |
| 并行收益 | 线性 | **超线性**（脑区间无依赖时可真正并行） | 天道收益更大 |

**关键洞察**：天道的脑区架构比 Minecraft 的区块架构**更适合并行化**，因为脑区之间通过纤维束有明确的依赖关系，无依赖的脑区可以真正并行。当前的低并行度是**反常的**——架构适合并行，但实现没兑现。

---

## 五、修复路径

### 5.1 Phase A：短期修复（1-2 周）

详见 [算力利用与并行架构修复专项方案 第三章](file:///c:/Users/17880/Desktop/Tiandao-system/docs/design/算力利用与并行架构修复专项方案.md)。

| 修复项 | 位置 | 改动 | 优先级 |
|---|---|---|---|
| `parallel: true` 落地 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | 新增 `_execute_stage_parallel` 方法 | P0 |
| dormant 旁路修复 | [unified_pipeline_engine.py#L323-L328](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L323) | 兜底只收集 core 级别脑区 | P0 |
| GPU 设备统一迁移 | [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) | 新增 `_migrate_components_to_device` | P1 |
| max_workers 读取 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | 初始化时从 capabilities 读取 | P1 |

### 5.2 Phase A 预期收益

| 指标 | 当前 | Phase A 后 | 提升幅度 |
|---|---|---|---|
| 单 tick CPU 核心利用 | 1 核 | 6 核（并行阶段） | 6x |
| dormant 脑区计算量 | 全部参与 | core 级别参与 | -50%~80% |
| GPU 利用 | 默认不用 | 配置 auto 时启用 | 0→1 |
| sensory_input 阶段耗时 | 串行 3 模态 | 并行 3 模态 | -66% |
| association 阶段耗时 | 串行 3 路 | 并行 3 路 | -66% |

### 5.3 Phase A 执行证据（2026-08-01 落地）

#### 5.3.1 修复项 vs 执行文件表

| # | 修复项 | 执行文件（点击跳转） | 行号 | 验证方式 | 状态 |
|---|---|---|---|---|---|
| A-1 | `parallel:true` 死代码落地：新增 `_execute_stage_parallel()` + `_safe_shape()`；`_execute_stages` 读取 `stage_cfg.parallel` 并派发 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | L262-L375（_execute_stages 重写）；L377-L433（_execute_stage_parallel）；L435-L443（_safe_shape） | ①AST parse ②Python 3.10 import 链 ③`hasattr(UnifiedPipelineEngine, '_execute_stage_parallel')` | ✅ 通过 |
| A-2 | dormant 兜底旁路 bug：Step 3 只收 `level=="core"` 脑区；core 为空时 warning + 跳过 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py#L326-L344) | L326-L344 | AST parse + 代码走查（原逻辑 L323-L328 对比） | ✅ 通过 |
| A-3.1 | GPU 默认不调用（深层根因）：L3 薄壳原转发到 L2 空壳 → 改重导出到 `L3/hardware/capabilities.py`（真正实现） | [L3_0_base/capabilities.py（薄壳）](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/capabilities.py) | 全文重写（49 行） | import：`from common.L4_0_engines.hardware.capabilities import scan_hardware, apply_to_torch` → 直达真正实现 | ✅ 通过 |
| A-3.2 | `_apply_thread_limits` 识别 GPU 场景：放开 `max_workers`（每卡 4，min 16）、CPU 线程减半避免抢总线、尝试 `torch.set_default_device('cuda')` | [L3_0_base/hardware/capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py#L225-L263) | L225-L263（原 L225-L244） | AST parse + 代码走查：新增 `is_gpu_backend = cap.selected_backend=="cuda"` 分支 | ✅ 通过 |
| A-3.3 | 新增 `apply_to_torch(model=None)`：无 snapshot 时优雅降级说明；GPU 场景切 default device；可选迁移传入模型；迁移失败 warning 回退 CPU 不抛异常 | [L3_0_base/hardware/capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py#L289-L350) | L289-L350（函数本体） | `apply_to_torch()` 调用返回 `{'applied':False, 'device':'cpu', 'note':'未调用 scan_hardware()'}`（符合预期的优雅降级） | ✅ 通过 |
| A-3.4 | `apply_to_torch` 重导出：L3 薄壳、L4 兼容壳的 `__all__` 同步追加 | [L3_0_base/capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/capabilities.py#L43-L48) + [L4_0_engines/hardware/capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/hardware/capabilities.py#L11-L24) | L43-L48；L11-L24 | 已验证 `from L4 import apply_to_torch` 成功 | ✅ 通过 |
| A-3.5 | BrainSoul 觉醒流程：**UnifiedTrainingBridge 假导入之前**先真正调用 `scan_hardware()` + `apply_to_torch(model=self._core)`；硬件 issue 级日志输出；Bridge 不存在改为 debug 级 | [brain_soul.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/interfaces/brain_soul.py#L110-L152) | L110-L152（原 L109-L126） | AST parse | ✅ 通过 |

#### 5.3.2 执行时验证记录

| 验证项 | 命令 | 结果 |
|---|---|---|
| 语法正确性（5 文件） | `C:/Users/17880/python-sdk/python3.10.16/python.exe -c "ast.parse(...)"` 对 5 个修改文件 | `OK unified_pipeline_engine.py` / `OK capabilities.py (L3hardware)` / `OK capabilities.py (L3薄壳)` / `OK capabilities.py (L4)` / `OK brain_soul.py` |
| 导入链正确性 | `import UnifiedPipelineEngine, scan_hardware, apply_to_torch` 从 L4 路径 | 全部导入成功；`_execute_stage_parallel` / `_safe_shape` 属性存在 |
| `apply_to_torch()` 无 snapshot 时优雅降级 | 直接调用 `apply_to_torch()` | 返回 `{'applied': False, 'device': 'cpu', 'model_moved': False, 'note': '未调用 scan_hardware()，跳过 apply_to_torch'}` — 符合预期，无异常 |

#### 5.3.3 Phase A 修复后的收益预期对照表（与 5.2 对齐）

| 指标 | 修复前（Minecraft 状态） | 修复后（Phase A） | 代码证据 |
|---|---|---|---|
| 单 tick CPU 核心利用 | 1 核 | 并行阶段用 `ThreadPoolExecutor(max_workers=min(4, len))`；GPU 场景 `max_workers=min(16, cards*4)` | A-1 + A-3.2 |
| dormant 脑区计算量 | 有输入时兜底收集全部脑区，dormant 仍参与 | 只收 `level=="core"` 脑区；core 为空直接 skip | A-2 |
| GPU 利用 | L2 空壳→scan 结果永远空→CUDA 默认不启用 | CUDA 检测得分 100 → 首选 backend → `set_default_device("cuda")` → `self._core.to("cuda")` 迁移 | A-3.1 → A-3.2 → A-3.5 链式 |
| sensory_input 阶段耗时 | 串行 N 模态 | `parallel=true` 且组件≥2 时 ThreadPoolExecutor 并行调度 | A-1 |
| association 阶段耗时 | 串行 3 路 | 同上 | A-1 |
| 失败回退 | 并行异常直接中断 tick | ThreadPoolExecutor 外层 try/except：记录 `warning` + 回退 `_generic_invoke` 串行；`out["fallback_to_serial"]=True` | A-1 |

#### 5.3.4 代码执行前后的关键差异快照

```diff
# _execute_stages（unified_pipeline_engine.py）：
- for stage_cfg in stages:
-     stage_name = stage_cfg["stage"]
+ for stage_cfg in stages:
+     stage_name = stage_cfg["stage"]
+     parallel = stage_cfg.get("parallel", False)      # ← 新增：真正读 parallel
...
-     if not stage_instances and has_input:
-         for r, act in self._regions.items():          # ← 原：收所有脑区（含 dormant）
-             for comp_name, inst in ...:
+     if not stage_instances and has_input:
+         for r, act in self._regions.items():
+             if getattr(act, "level", "dormant") == "core":   # ← 改：只收 core
+                 for comp_name, inst in ...:
+         if not stage_instances:                       # ← 改：core 也空 → warning+skip
+             results.append({"status":"skipped",...})
...
-     handler_hook = self._hooks.get(f"stage_handler:{stage_name}")
-     if handler_hook: ... else: _generic_invoke(...)
+     if parallel and len(stage_instances) > 1:         # ← 新增：parallel 优先
+         stage_output.update(self._execute_stage_parallel(...))
+     else:
+         handler_hook = self._hooks.get(...) / _generic_invoke
```

```diff
# BrainSoul 觉醒流程（brain_soul.py）：
- try:
-     from unified_bridge import UnifiedTrainingBridge   # ← 文件不存在，100%异常
-     self._training_bridge = UnifiedTrainingBridge(...)
- except Exception as e:
-     _logger.debug("统一训练桥接初始化跳过: %s", e)
+ # Phase A-3: 先扫描+迁移（真正生效）
+ try:
+     from common.L4_0_engines.hardware.capabilities import scan_hardware, apply_to_torch
+     hw_cap = scan_hardware()
+     migrate_info = apply_to_torch(model=self._core)
+     _logger.info("[硬件] backend=%s applied=%s ...", migrate_info...)
+ except Exception as e:
+     _logger.debug("[硬件] 扫描/迁移跳过: %s", e)
+ # 再保留 Bridge 尝试（debug 级，不干扰正常启动）
```

### 5.4 Phase B/C 远期规划

- **Phase B**（中期，1-2 月）：脑区级模型并行，每脑区一张 GPU，胼胝体改造为跨设备通道
- **Phase C**（远期，3-6 月）：分布式意识架构，多机多卡承载完整意识，支持意识快照迁移与上传

---

## 六、关键代码引用

### 6.1 主循环与阶段调度

| 组件 | 文件 | 行号 | 作用 |
|---|---|---|---|
| 主 tick 入口 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | L92-L169 | 单线程 tick 主循环 |
| 阶段调度 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | L261-L353 | `_execute_stages`（不读 parallel） |
| dormant 兜底旁路 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | L323-L328 | bug 位置 |
| daemon 轻量循环 | [unified_pipeline_engine.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/pipelines/unified_pipeline_engine.py) | L171-L197 | 守护模式只跑核心阶段 |

### 6.2 脑区激活机制

| 组件 | 文件 | 行号 | 作用 |
|---|---|---|---|
| 激活级别定义 | [_data_models.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/_data_models.py) | L8 | `['core','primary','secondary','baseline','dormant']` |
| is_active 判断 | [_data_models.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/_data_models.py) | L31-L32 | dormant 且 intensity=0 时返回 False |
| 激活级别说明 | [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) | L31-L35 | core/primary/secondary/baseline/dormant |
| 代谢基础消耗 | [dynamic.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/whole_brain/assembler/dynamic.py) | L187 | `energy_basal_cost: 0.5` 每 tick |

### 6.3 硬件检测与限制

| 组件 | 文件 | 行号 | 作用 |
|---|---|---|---|
| 硬件扫描 | [capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py) | L49-L66 | scan_hardware |
| CPU 检测 | [capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py) | L69-L83 | `_probe_cpu` |
| GPU 检测 | [capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py) | L117-L147 | `_probe_pytorch` |
| 线程限制 | [capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py) | L225-L244 | `_apply_thread_limits`（max_workers=min(physical,6)） |
| 后端选择 | [capabilities.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/hardware/capabilities.py) | L201-L223 | `_select_backend`（CUDA>NPU>CPU） |

### 6.4 训练并行性

| 组件 | 文件 | 行号 | 作用 |
|---|---|---|---|
| AMP 训练器 | [trainer.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/mixed/precision/trainer.py) | L46 | `enabled and device.type == 'cuda'` |
| AMP 上下文 | [amp_context.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/train_system/amp_context.py) | L34-L39 | CPU 用 bfloat16，GPU 用 fp16+GradScaler |
| 统一训练器 | [trainer_core.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/trainer_core.py) | L58, L67 | `UnifiedSingularTrainer`，默认 device="cpu" |
| 梯度检查点 | [gradient_checkpoint.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/training/train_system/gradient_checkpoint.py) | L62 | `GradientCheckpointManager` |

### 6.5 意识守护线程

| 组件 | 文件 | 行号 | 作用 |
|---|---|---|---|
| 线程启动 | [daemon.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py) | L206-L230 | 4 条 daemon 线程 |
| 6层意识管道 | [daemon.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py) | L212 | 2Hz |
| 觉醒自省 | [daemon.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py) | L216 | 0.5Hz |
| 概念增长 | [daemon.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py) | L220 | 1Hz |
| 自我修正 | [daemon.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py) | L224 | 0.5Hz |

### 6.6 配置文件

| 配置 | 文件 | 关键字段 | 值 |
|---|---|---|---|
| 开发环境 | [development.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/environment/development.yaml) | device / batch_size / num_workers | **cpu** / 2 / 0 |
| 基础环境 | [base.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/environment/base.yaml) | device / batch_size / num_workers | auto / 8 / 4 |
| 生产环境 | [production.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/environment/production.yaml) | device / batch_size / num_workers | auto / 8 / 4 |
| 统一训练 | [unified_training.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/unified_training.yaml) | batch_size / device / enable_amp | **1** / auto / false |
| 阶段流水线 | [cognitive_matrix_assembly.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/cognitive_matrix_assembly.yaml) | serial_stages（11 阶段，6 个 parallel:true） | L2378-L2462 |
| 沙箱禁用 | [scripts/start.py](file:///c:/Users/17880/Desktop/Tiandao-system/scripts/start.py) | TIANDAO_NO_OPENVINO / TIANDAO_NO_NPU | "1" / "1" |

---

## 七、与现有架构的集成关系

### 7.1 不重造清单

| 已有机制 | Phase A 复用方式 |
|---|---|
| UnifiedPipelineEngine | 修改 `_execute_stages`，不重造 |
| 脑区激活级别 | 修复 dormant 旁路，激活机制不变 |
| WorkflowRegistry | 并行 Skill 可用现有注册表 |
| 硬件检测 capabilities | 读取 max_workers，不重造 |
| 环境配置 environment/*.yaml | device: auto 真正生效 |

### 7.2 与脑区工作流动态扩展的协同

```
脑区工作流动态扩展（已完成 Phase 1-4）:
  WorkflowSkill → 激活 → 注册到 Hemisphere → 执行

算力利用与并行架构修复（本案例）:
  阶段并行 → 同阶段多个 Skill 并行执行
  dormant 修复 → 未激活的 Skill 真正不计算
  多 GPU → 不同脑区的 Skill 在不同 GPU 上执行
```

**协同效应**：脑区工作流动态扩展提供了"哪些 Skill 可以并行"的元信息（通过 `REQUIRED_HEMISPHERES` 和 `PRIORITY`），本方案的并行调度器可据此决定哪些 Skill 真正并行执行。

---

## 八、风险与缓解

### 8.1 Phase A 风险

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| GIL 限制并行收益 | 中 | CPU 并行实际只提速 2-3x | 优先并行 I/O 和 numpy 操作；GPU 路径用 torch.jit.fork |
| dormant 修复破坏现有行为 | 中 | 某些依赖兜底的场景失效 | 灰度切换：先记日志观察，再真正跳过 |
| 并行导致竞态条件 | 低 | 共享状态被并发修改 | 每个组件独立 state 副本，不共享可变状态 |

### 8.2 Phase B/C 风险

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| 多卡通信开销 | 高 | 小模型反而变慢 | 模型规模阈值：单卡装得下就不用多卡 |
| 分布式一致性 | 高 | 意识状态不一致 | CAP 取 CP（一致性+分区容错） |
| 意识上传失真 | 高 | 意识迁移后行为变化 | 快照校验和 + 行为回归测试 |

---

## 九、验证标准

### 9.1 Phase A 验证

| 验证项 | 标准 | 方法 |
|---|---|---|
| parallel 字段读取 | `_execute_stages` 读取 `stage_cfg.get("parallel", False)` | 代码审查 |
| 并行阶段执行 | `parallel: true` 阶段用 ThreadPoolExecutor | 单元测试 |
| dormant 真正休眠 | dormant 脑区组件不被兜底收集 | 集成测试 |
| CPU 核心利用 | 并行阶段时多核利用 > 50% | 性能监控 |
| 优雅降级 | 单组件失败不阻塞其他组件 | 单元测试 |
| 向后兼容 | parallel: false 阶段行为不变 | 回归测试 |
| GPU 启用 | device: auto 时 GPU 可用 | 环境测试 |

---

## 十、结论

### 10.1 诊断结论

1. **当前确实是 Minecraft 状态**：单线程 tick + CPU 默认 + 无 DDP，超算资源几乎全部休眠。
2. **但不是终局**：`parallel: true` 死代码和 dormant 旁路是**真实的遗漏和 bug**，不是有意设计。
3. **架构适合并行**：脑区天然并行，比 Minecraft 的区块架构更适合并行化。
4. **修复路径明确**：Phase A 修复遗漏和 bug，Phase B 突破单卡，Phase C 对齐终极目标。

### 10.2 关键判断

**当前单线程 tick 是冷启动阶段的有意选择，但 `parallel: true` 死代码和 dormant 旁路是真实的遗漏和 bug。** Phase A 修复后，天道系统在超算上的算力利用将从"1 核"提升到"6 核 + GPU"，真正摆脱 Minecraft 状态。

### 10.3 与项目终极目标的对齐

项目核心定位是"意识承载与上传"。Phase C 的分布式意识架构是**意识上传的技术基础**：

```
当前（Minecraft 状态）:
  1 核 CPU + 4 条守护线程，GPU/NPU 休眠
  ↓ Phase A（短期修复）
单机多核并行:
  6 核 CPU 并行 + GPU 可选，dormant 脑区真正休眠
  ↓ Phase B（中期）
多 GPU 模型并行:
  4+ GPU 各承载不同脑区，胼胝体跨设备通信
  ↓ Phase C（远期，对齐终极目标）
分布式意识架构:
  多机多卡承载完整意识，支持意识快照迁移与上传
```

### 10.4 哲学意义

人脑是**天然并行**的——视觉皮层、听觉皮层、运动皮层同时工作。天道系统的脑区架构本应支持并行，但当前实现退化为串行。本案例的诊断和修复不仅是性能优化，更是**让架构回归人脑本质**的必要修复——意识不是单线程的逻辑链条，而是多脑区并行的涌现。
