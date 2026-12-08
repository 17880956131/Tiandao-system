# 组件接线编排规则（RCO — Rule for Component Orchestration）

> 日期：2026-08-04 | 版本：v1.0.0 | 适用范围：全项目所有模块激活与接线
> 依据：project_memory.md L16-L17 + user_profile.md 动态激活硬约束 + 补丁方法论（2026-08-02）

## 一、规则总则

### R1 禁止硬编码接线（强制性）

任何模块/组件的激活与调用**不得**通过以下方式：

- ❌ 在消费方文件中硬编码 `from xxx import YYY; obj = YYY()` 并直接调用
- ❌ 为每个组件单独写 `_init_*` 方法（如 `_init_decision`、`_init_imagination`）
- ❌ 在消费方函数中逐个 if-check 组件是否为 None 然后 init

**唯一允许的接线方式**：配置注册 + 统一动态加载器 + 消费方仅插 ≤5 行触发调用。

### R2 配置驱动注册（强制性）

每个待激活的组件必须有配置条目，包含以下必填字段：

```yaml
component_name:
  class_path: common.xxx.yyy         # importlib 可用的模块路径
  class_name: ClassName              # 类名
  policy: lazy|startup|manual        # 激活策略
  priority: 0-100                    # 激活优先级（越小越早）
  hook_point: perception|generation|training|startup  # 触发点
  description: 简短描述
  # 可选：
  known_issue: 描述                  # 已知问题，L8 降级时日志输出
  requires: [依赖项]                 # 外部依赖（缺 → L8 降级）
  enabled: true                      # 是否激活
```

### R3 统一动态加载器（强制性）

所有消费方（e2e_bridge、dynamic.py、start.py 等）必须通过**唯一 loader** 激活组件：

```python
# 消费方侧 ≤5 行接线
if self._registry_loaded is None:
    self._load_component_registry()   # 读配置 → importlib 批量动态加载
```

禁止在消费方侧出现任何 `import ComponentClass` 或 `_init_componentname()` 调用。

### R4 双模式实例化

加载器必须支持：

- **BaseSingleton 类** → `cls.get_instance()`（单例模式）
- **普通类** → `cls()`（构造实例）
- 自动检测：`hasattr(cls, "get_instance")`

### R5 L8 降级 — 单组件失败不崩溃（强制性）

加载器遍历配置注册项时，单个组件激活失败 → 记录错误 → 跳过 → 继续下一个。

禁止因单组件激活失败而中止整个加载过程。

### R6 L13 激活报告 — 每组件可审计（强制性）

加载器必须为每个组件输出激活状态报告，包含：

```python
{
    "component_name": {
        "ok": True/False,
        "class": "ClassName",
        "error": None/"ModuleNotFoundError: ...",
        "policy": "lazy",
        "hook_point": "perception",
    }
}
```

消费方 `get_activation_report()` 必须包含 `component_registry` 字段。

### R7 补丁分层

- **修复型**（原文件 bug → 本就该改）→ 就地修改 + 直接 import（≤5 行）
- **扩展型**（新增功能/组件 → 原文件无需改）→ 配置注册 + 统一加载器

参考：project_memory.md 补丁分层策略（2026-08-02）。

### R8 priority 字段（强制性，project_memory.md L17）

配置注册表中每个组件必须含 `priority` 字段以明确加载顺序。

### R9 新增连接 = 加一条 wiring_rule（强制性，project_memory.md L16）

任何新增的连接关系 → 在配置注册表中加一条 wiring_rule。

**禁止**新建 `*_bridge.py`/`*_adapter.py` 硬编码连接文件。

---

## 二、违规范例

### ❌ 违规：硬编码 init 方法

```python
# e2e_language_bridge.py（违规）
def _init_decision(self):
    from xxx import ConsciousnessDecisionGateway
    self._decision = ConsciousnessDecisionGateway.get_instance()

def _init_imagination(self):
    from xxx import ImaginationGateway
    self._imagination = ImaginationGateway.get_instance()
```

问题：每个组件一个 init 方法，新增组件需改代码，违反 R1/R9。

### ✅ 合规：配置驱动统一加载

```python
# e2e_language_bridge.py（合规）
def _load_component_registry(self):
    cfg = self._read_config("component_registry.yaml")
    import importlib
    for name, spec in cfg.items():
        try:
            mod = importlib.import_module(spec["class_path"])
            cls = getattr(mod, spec["class_name"])
            inst = cls.get_instance() if hasattr(cls, "get_instance") else cls()
            self._registry[name] = inst
        except Exception as e:
            self._registry_errors[name] = str(e)  # L8
```

### ❌ 违规：消费方逐个检查

```python
# 违规
if self._decision is None: self._init_decision()
if self._imagination is None: self._init_imagination()
if self._vocab_growth is None: self._init_vocab_growth()
```

### ✅ 合规：统一触发

```python
# 合规
self._ensure_registry_loaded()
self._dispatch(perception)  # 按 hook_point 自动分发
```

---

## 三、现有违规修正计划

| 违规项 | 位置 | 修正方式 |
|---|---|---|
| 10 个独立 `_init_*` 方法 | e2e_language_bridge.py | 统一到 `_load_component_registry()` |
| 逐个 `if _xxx is None: _init_xxx()` | `_hud_enhanced_semantic` L408-534 | 统一到 `_ensure_registry_loaded()` 单次触发 |
| AutonomousLoop 硬编码 import | start.py L407 | 注册到配置 + 统一 loader（修复型保留 ≤5 行） |
| 未含 priority 字段 | component_registry.yaml | 补充 priority 字段 |

---

## 四、消费方接线模板（≥5 行限额）

```python
# ── 在消费方首次需要组件时触发（≤5 行） ──
if not self._activation.get("component_registry", {}).get("ok"):
    self._load_component_registry()
```

`_load_component_registry()` 的逻辑在**专用 loader 模块**中实现（不堆在消费方文件内）。
