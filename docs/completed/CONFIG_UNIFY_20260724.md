# 配置统一与金字塔激活专项方案

> 文档编号: CONFIG_UNIFY_20260724
> 日期: 2026-07-24
> 状态: 方案已确定
> 前置文档: ROOT_CAUSE_20260724.md

---

## 一、为什么要重复实现？— 注册表系统的历史真相

### 1.1 系统中存在的4套并行注册体系

| 体系 | 核心文件 | 管什么 | 在主链路中使用？ |
|------|---------|--------|-----------------|
| **A. 元数据中心** | [module_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/module_registry.yaml) (1674模块) | python_path 字符串、层、脑区 | ❌ 仅做源码定位，不做实例查找 |
| **B. 别名注册表** | [alias_registry.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/alias_registry.yaml) (9类映射) | 别名→真实名、薄壳路径 | ⚠️ 部分使用（薄壳段+component_name_map） |
| **C. 配置集成器** | [integrator.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/config/integrator.py) (ConfigIntegrator) | 9层解析+自动扫描+3配置联动 | ❌ **未在bootstrap链路中调用**，仅测试用 |
| **D. 实例注册表** | [module_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L2_0_tools/connectors/module_registry.py) (ModuleRegistry, 新建) | 运行时模块实例 | ✅ 被 RuntimeCallOrchestrator 使用 |

另外还有：
| **E. 组件注册中心** | [central_registry.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L3_0_base/base/registry/central_registry.py) | services/tools/components/models | 独立体系，与上面4套无交叉 |
| **F. 手工映射(已废弃)** | [module_name_map.yaml](file:///c:/Users/17880/Desktop/Tiandao-system/configs/wiring/module_name_map.yaml) (40条) | 概念名→system属性路径 | ❌ 死代码，36/40条错误 |

### 1.2 重复实现的根因

**三个根本性断裂导致了重复实现：**

#### 断裂1：静态元数据 vs 运行时实例

```
module_registry.yaml 存储:           运行时需要的是:
  module_id: tiandao.thalamus          thalamus 实例对象
  python_path: common.L4_0...          (在 _extension_modules 字典里)
  layer: 4
  brain_region: thalamus
                ↓
  没有任何代码把两者打通
```

`module_registry.yaml` 有 1674 个模块的 python_path，但没有代码在 bootstrap 时根据这些路径导入并实例化模块。模块实例化由 `wiring_rules.yaml` → `BootstrapWiringAdapter` 独立完成，注册到 `_extension_modules` 字典。两者无关联。

#### 断裂2：ConfigIntegrator 设计良好但从未启用

[ConfigIntegrator](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L1_0_definitions/config/integrator.py) 设计了：
- 9层 `get_real_module()` 解析（别名→module_id→python_path→导入）
- 自动扫描所有 `BaseModule` 子类
- 联动 `module_registry.yaml` + `alias_registry.yaml` + `shell_resolution.yaml`
- `auto_sync_registry()` 自动追加新模块到 yaml

**但生产代码的 bootstrap 链路从未调用 `ConfigIntegrator.get_instance()`**。它只在 `tests/` 和诊断脚本中被实例化。所有能力都是死的。

且 ConfigIntegrator 的 `get_real_module()` 返回的是 **python_path 字符串**（如 `"common.L4_0_engines.cognitive.thalamus"`），需要再 `__import__` 才能拿到类对象。而 RuntimeCallOrchestrator 需要的是**已实例化的模块对象**。目标不匹配。

#### 断裂3：module_name_map.yaml 是过渡期止血方案

当发现"模块激活率极低（3/50+）"时，快速创建了一个 40 条的手工映射表。但因为：
- 映射路径指向 `system.thalamus`（system 对象上没有这个属性）
- 实际模块在 `orch._extension_modules["thalamus"]` 里
- `_resolve_by_path` 不支持字典路径

导致 36/40 条映射全部错误。

### 1.3 为什么会重复实现

```
时间线:
  ┌─────────────────────────────────────────────────────────────┐
  │ 第1阶段: module_registry.yaml + ConfigIntegrator            │
  │   目标: 元数据中心 + 配置联动                                 │
  │   问题: 返回 python_path 字符串, 不是实例对象                │
  │   结果: 未接入主链路, 仅做源码定位                            │
  ├─────────────────────────────────────────────────────────────┤
  │ 第2阶段: alias_registry.yaml                                 │
  │   目标: 9类别名映射 + 薄壳路径                                │
  │   问题: 与 ConfigIntegrator 部分重叠, 但独立加载             │
  │   结果: 薄壳段被使用, 别名段仅 ConfigIntegrator 内部用        │
  ├─────────────────────────────────────────────────────────────┤
  │ 第3阶段: module_name_map.yaml (止血方案)                      │
  │   目标: 解决模块激活率低的问题                                │
  │   问题: 映射路径错误, 36/40条失效                             │
  │   结果: 死代码                                                │
  ├─────────────────────────────────────────────────────────────┤
  │ 第4阶段: ModuleRegistry (新建)                                │
  │   目标: 运行时实例的单一事实来源                              │
  │   解决: 递归收集 _extension_modules, 解析率 23%→64%          │
  │   问题: 与 ConfigIntegrator 能力重叠, 但未整合                │
  └─────────────────────────────────────────────────────────────┘
```

**根本原因：每套体系解决的是不同层面的问题，但没有一个统一架构把它们串联起来。**

| 层面 | 现有方案 | 问题 |
|------|---------|------|
| 配置层（yaml） | module_registry.yaml + alias_registry.yaml | 有数据，无人用 |
| 解析层（python_path→类） | ConfigIntegrator | 有能力，未启用 |
| 实例层（对象查找） | ModuleRegistry (新建) | 能查找，但未整合配置层 |
| 组件层（服务注册） | CentralRegistry | 独立体系，无交叉 |

---

## 二、统一方案：四层合一

### 2.1 设计原则

**一个注册表，四个层次，单一入口**

```
┌──────────────────────────────────────────────────────┐
│           统一模块注册表 (UnifiedModuleRegistry)       │
│                                                      │
│  ┌──────────────────────────────────────────────┐    │
│  │  Layer 1: 元数据层 (从 module_registry.yaml)  │    │
│  │  module_id → python_path, layer, brain_region │    │
│  └──────────────────┬───────────────────────────┘    │
│                     ↓                                │
│  ┌──────────────────────────────────────────────┐    │
│  │  Layer 2: 别名层 (从 alias_registry.yaml)     │    │
│  │  alias → canonical name                       │    │
│  └──────────────────┬───────────────────────────┘    │
│                     ↓                                │
│  ┌──────────────────────────────────────────────┐    │
│  │  Layer 3: 实例层 (从 _extension_modules)      │    │
│  │  name → module instance (运行时对象)           │    │
│  └──────────────────┬───────────────────────────┘    │
│                     ↓                                │
│  ┌──────────────────────────────────────────────┐    │
│  │  Layer 4: 金字塔层 (从 layers.yaml)           │    │
│  │  module → pyramid_layer (L0-L6)               │    │
│  └──────────────────────────────────────────────┘    │
│                                                      │
│  统一入口: resolve(name) → (instance, meta)           │
│  废弃: module_name_map.yaml, ConfigIntegrator 的9层解析 │
└──────────────────────────────────────────────────────┘
```

### 2.2 核心改造

#### 改造1：ModuleRegistry 整合 ConfigIntegrator 的配置加载能力

现有 ModuleRegistry 只收集运行时实例（Layer 3）。改造为：

1. **启动时加载 module_registry.yaml** → 建立 module_id → python_path 映射（Layer 1）
2. **启动时加载 alias_registry.yaml** → 建立 alias → canonical name 映射（Layer 2）
3. **bootstrap 后收集 _extension_modules** → 建立 name → instance 映射（Layer 3，已有）
4. **加载 layers.yaml** → 为每个模块标注 pyramid_layer（Layer 4）

```python
# 改造后的 resolve 方法
def resolve(self, name: str) -> Tuple[Optional[Any], Optional[Dict]]:
    """统一解析: name → (instance, meta)

    解析顺序:
      1. 直接查实例层 (最快)
      2. 通过别名查实例层
      3. 通过 module_id 查元数据层 (返回 meta, instance=None)
    """
    # Layer 3: 实例层
    instance = self._instances.get(name)
    if instance is None:
        canonical = self._aliases.get(name)
        if canonical:
            instance = self._instances.get(canonical)

    # Layer 1: 元数据层
    meta = self._metadata.get(name)
    if meta is None:
        canonical = self._aliases.get(name)
        if canonical:
            meta = self._metadata.get(canonical)

    # Layer 4: 金字塔层
    if meta:
        layer = self._pyramid_layers.get(meta.get('module_id'))
        if layer:
            meta['pyramid_layer'] = layer

    return instance, meta
```

#### 改造2：废弃 module_name_map.yaml

- 删除 `_load_module_name_map` 方法（已是死代码）
- 删除 `module_name_map.yaml` 文件
- ModuleRegistry 的内置别名表替代它的功能

#### 改造3：废弃 ConfigIntegrator 的运行时解析角色

- ConfigIntegrator 保留其 `auto_sync_registry()` 能力（维护 module_registry.yaml）
- 但其 `get_real_module()` 9层解析不再需要（ModuleRegistry 直接查实例）
- 删除 RuntimeCallOrchestrator 中对 ConfigIntegrator 的引用（已是死代码）

#### 改造4：激活金字塔层信息

- ModuleRegistry 在收集模块时，从 layers.yaml 加载金字塔层映射
- 每个模块的元信息中包含 `pyramid_layer` 字段
- 训练循环可按层过滤模块（如"只训练 L4 层模块"）

---

## 三、实施计划

### Phase 1: 整合配置加载 (P0)
1. 改造 ModuleRegistry，启动时加载 module_registry.yaml + alias_registry.yaml
2. 建立 module_id → python_path → instance 的完整链路
3. 删除 module_name_map.yaml 和相关死代码

### Phase 2: 激活金字塔 (P1)
1. 加载 layers.yaml，为模块标注 pyramid_layer
2. 训练循环支持按层过滤
3. 模块激活统计按层分组

### Phase 3: 统一入口 (P1)
1. 所有配置加载通过 ModuleRegistry 统一入口
2. CentralRegistry 的组件注册也通过 ModuleRegistry
3. 废弃 ConfigIntegrator 的运行时角色

---

## 四、预期效果

| 指标 | 现状 | 目标 |
|------|------|------|
| 注册体系数量 | 4套并行 | 1套统一 |
| 配置文件加载入口 | 各子系统自读 | ModuleRegistry 统一加载 |
| module_registry.yaml 使用 | 仅源码定位 | 元数据+实例查找+层信息 |
| module_name_map.yaml | 40条死代码 | 废弃删除 |
| ConfigIntegrator | 未启用 | 保留auto_sync, 废弃运行时解析 |
| 金字塔层信息 | 死数据 | 参与训练调度 |
| 模块解析率 | 64% | >90% |
