# 别名衍射与空壳衍射专项文档

## 一、问题背景

### 1.1 核心问题

系统中存在三套配置驱动机制，但它们之间是**断裂的**：

| 机制 | 配置文件 | 设计职责 | 实际状态 |
|------|----------|----------|----------|
| 接线规则 | `wiring_rules.yaml` | 模块实例化与属性注入 | ✅ 正常工作 |
| 别名注册表 | `alias_registry.yaml` | 旧名称 → 真实名称映射 | ❌ **未被 wiring 阶段使用** |
| 空壳衍射表 | `shell_resolution.yaml` | 空壳路径 → 真实实现路径 | ❌ **未被导入阶段使用** |
| 模块集成配置 | `module_integration.yaml` | 权威模块注册 | ⚠️ 只有 54 个模块（从子目录加载） |

### 1.2 根因

`BootstrapWiringAdapter._wire_one()` 直接用 `importlib.import_module(import_path)` 硬导入，**完全绕过了 ConfigIntegrator**：

```python
# 修复前
def _wire_one(self, rule, dry_run: bool = False):
    import_path = comp.get("import_path", "")
    class_name = comp.get("class_name", "")
    mod = _safe_import(import_path, class_name)  # ← 直接导入，无别名解析
    ...
```

**后果**：
- 如果 `import_path` 指向空壳路径 → 导入失败
- 如果配置中使用了旧名称 → 找不到模块
- 别名机制形同虚设，只在验证脚本中被检查

### 1.3 断裂规模

| 类别 | 数量 | 说明 |
|------|:----:|------|
| 别名映射总数 | 39 | `alias_registry.yaml` 中定义 |
| 空壳衍射总数 | 41 | `shell_resolution.yaml` 中定义 |
| 已注册模块数 | 54 | `module_integration.yaml` + modules/ 子目录 |
| ConfigIntegrator 检测 gap 数 | 35 | 有别名/空壳但未注册的模块 |

## 二、修复方案

### 2.1 BootstrapWiringAdapter 接入 ConfigIntegrator

**文件**：[bootstrap_adapter.py#L100-L117](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/bootstrap_adapter.py#L100)

**修复逻辑**：
```python
# [别名衍射] 通过 ConfigIntegrator 解析真实路径
# 支持: 别名 → 真实模块名, 空壳路径 → 真实路径, 类名 → 模块路径
try:
    from common.L1_0_definitions.config.integrator import ConfigIntegrator
    _ci = ConfigIntegrator.get_instance()
    # 1. 先尝试用 import_path 解析
    _resolved_path = _ci.get_real_module(import_path)
    if _resolved_path and _resolved_path != import_path:
        import_path = _resolved_path
    else:
        # 2. 再尝试用 class_name 反向解析（类名 → 模块路径）
        _resolved_cls = _ci.resolve_class(class_name)
        if _resolved_cls is not None:
            cls_module = _resolved_cls.__module__
            if cls_module and cls_module != import_path:
                import_path = cls_module
except Exception:
    pass
```

**优先级顺序**：
1. `get_real_module(import_path)` — 检查 import_path 是否是别名/空壳路径
2. `resolve_class(class_name)` — 用类名反向查找模块路径
3. 原始 `import_path` — 兜底

### 2.2 RuntimeCallOrchestrator 接入别名解析

**文件**：[runtime_orchestrator.py#L88-L102](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/runtime_orchestrator.py#L88)

**修复逻辑**：
```python
def _resolve_module(self, module_key: str) -> Any:
    # 1. 直接查 _extension_modules
    ext = getattr(self._orchestrator, "_extension_modules", {})
    if module_key in ext:
        return ext[module_key]
    # 2. 直接查 orchestrator 属性
    if hasattr(self._orchestrator, module_key):
        return getattr(self._orchestrator, module_key)
    # 3. [新增] 别名衍射：查 ConfigIntegrator 别名映射
    try:
        from common.L1_0_definitions.config.integrator import ConfigIntegrator
        _ci = ConfigIntegrator.get_instance()
        _aliases = _ci.get_all_aliases()
        if module_key in _aliases:
            real_name = _aliases[module_key]
            # 用真实名再查一遍
            if real_name in ext:
                return ext[real_name]
            if hasattr(self._orchestrator, real_name):
                return getattr(self._orchestrator, real_name)
    except Exception:
        pass
    return None
```

### 2.3 Bootstrap 中启用自动发现

**文件**：[bootstrap.py#L436-L444](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py#L436)

**修复逻辑**：
```python
# [别名衍射] 自动发现并注册遗漏模块
try:
    from common.L1_0_definitions.config.integrator import ConfigIntegrator
    _ci = ConfigIntegrator.get_instance()
    _missing = _ci.auto_register_missing_modules(self)
    if _missing:
        print(f"  🔍 别名衍射: 自动发现 {len(_missing)} 个遗漏模块")
except Exception as _e:
    print(f"  ⚠ 别名衍射发现失败: {_e}")
```

## 三、别名映射分类

### 3.1 多对一别名（多个旧名 → 一个真实模块）

| 真实模块 | 别名数量 | 旧名称 |
|----------|:------:|--------|
| spiking_cnn | 2 | snn_action_generator, snn_lif |
| triple_verifier | 2 | triple_line_verification, bidirectional_verification |
| cognitive_system | 3 | cognitive_multimodal_loop, cognitive_matrix_unified, cognitive_consciousness_matrix |
| consciousness_backend | 2 | hilbert_consciousness_space, cognitive_hilbert_bridge |
| mind_map | 2 | mind_map, mind_map_fusion |
| concept_graph | 2 | concept_graph, concept_graph_int |
| ssm | 2 | ssm, selective_state_space |

### 3.2 重命名别名（旧名 → 新名）

| 旧名称 | 新名称 |
|--------|--------|
| bidirectional_verification_loop | verification_loop |
| dual_line_training_orchestrator | dual_line_orchestrator |
| trainable_consciousness_bridge | continuous_bridge |
| physical_data_trainer | physical_trainer |
| output_ensemble | ensemble |
| info_geo_optimizer | info_geo |
| training_pipeline_controller | infra/version |
| cognitive_execution_system | cognitive_system |
| backprop_learner | bp_learner |
| meta_learning_modulator | meta_modulator |
| visual_cognitive_bridge | vc_bridge |
| iit_integration | iit_system |

## 四、空壳衍射分类

### 4.1 已修复的空壳（re_export 模式）

shell_resolution.yaml 中记录了 41 条空壳衍射映射，包括：
- `tiandao_core_model` → `SelfAssemblingModel`
- `align_fc` → 真实实现
- `fusion_weight` → 真实实现
- ...

### 4.2 状态类型

| 状态 | 说明 |
|------|------|
| `real_impl` | 空壳已重写为真实实现 |
| `re_export` | 通过 `__getattr__` 重定向到真实实现 |
| `deprecated` | 已废弃，仅保留兼容 |

## 五、修改文件清单

| 文件 | 修改内容 |
|------|----------|
| [bootstrap_adapter.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/bootstrap_adapter.py) | `_wire_one` 接入 ConfigIntegrator 路径解析 |
| [runtime_orchestrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/runtime_orchestrator.py) | `_resolve_module` 接入别名解析 |
| [bootstrap.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_2_services/orchestrators/self/evolving/orchestrator/bootstrap.py) | 启用 `auto_register_missing_modules` |

## 六、架构变化

### 修复前

```
wiring_rules.yaml
    ↓ (直接 import)
BootstrapWiringAdapter._wire_one()
    ↓ (硬编码属性名)
_extension_modules / bootstrap 属性
    ↓ (硬编码属性名)
RuntimeCallOrchestrator._resolve_module()

alias_registry.yaml ──────✗ 未被使用───────┐
shell_resolution.yaml ───✗ 未被使用───────┤
module_integration.yaml ─✗ 未被使用───────┘
```

### 修复后

```
wiring_rules.yaml
    ↓
BootstrapWiringAdapter._wire_one()
    ↓ 调用 ConfigIntegrator.get_real_module()
    ↓ (别名解析 → 空壳衍射 → 类名反查)
_extension_modules / bootstrap 属性
    ↓
RuntimeCallOrchestrator._resolve_module()
    ↓ 调用 ConfigIntegrator.get_all_aliases()
    ↓ (别名 → 真实属性名)
模块实例

alias_registry.yaml ──────✅ 被两处使用─────┐
shell_resolution.yaml ───✅ 被导入使用──────┤
module_integration.yaml ─✅ 被注册使用──────┘
```

## 七、注意事项

1. **异常隔离**：所有 ConfigIntegrator 调用都在 try/except 中，即使别名系统出错也不影响主流程。

2. **向后兼容**：如果别名解析失败，会回退到原始 import_path，不会破坏现有工作的模块。

3. **性能影响**：`ConfigIntegrator.get_instance()` 是单例，每次调用不重新加载配置，开销可忽略。

4. **35 个 gap**：ConfigIntegrator 检测到 35 个"有别名但未注册"的 gap，但这些大部分是**设计上的别名映射**（旧名→新名），不是真正的遗漏模块。`auto_register_missing_modules` 会尝试实例化这些模块，但其中很多可能没有对应的类（只是概念别名）。
