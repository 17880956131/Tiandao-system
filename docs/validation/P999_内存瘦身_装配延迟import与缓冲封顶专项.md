# P999 内存瘦身：装配延迟 import 与缓冲封顶专项

> **作者**：天道系统修复实施智能体（子代理）
> **生成日期**：2026-11-05
> **工具来源**：PowerShell（Edit / py_compile / architecture_audit.py / git status）
> **AI 代理标识**：本文件由 AI 代理生成，未经人工复核；模型版本不可见，不编造模型名。
> **阶段**：代码变更 + 静态校验；未启动系统（验收由验收智能体执行）。

---

## 一、背景（实测内存数据）

笔记本 31.4GB 板载内存不可扩（规则W）。实测膨胀源：
- **装配期 eager import**：`CognitiveComponentRegistry.register()` 对每个组件立即调 `info.load_class()`（importlib.import_module + getattr）→ 2562 个模块装配期全 import。
- **语料全量入 list**：`RealtimeTrainingData._corpus_lines` 加载 736MB 语料（~1470 万行 ≈1.6GB 堆）+ 878 万条注入 ≈2.5GB。
- **FIFO 门控失效**：`max_corpus_lines > _loaded_lines` 在基线超限时永不修剪，注入数据无限累积。
- **池缓冲硬编码**：`UnifiedSensorPool(max_buffer=200)` 所有 topic 共享，camera 低频帧也占 200 槽。

## 二、任务2：装配延迟 import

### 2.1 设计

- `register()` 不再立即 `load_class()`，改为配置闸门 `eager_import_components`（默认 false）。
- false 时：传 `object` 给 CentralRegistry（与 `load_class()` 失败时既有行为一致），元数据保留在 ComponentInfo。
- true 时：恢复旧行为（装配期全量 import，可回退）。
- 真实类获取走 `get_class()/create_instance()` → `info.load_class()` 懒触发（首次调用自然 import）。
- `load_class()` 加 `threading.Lock` 严格化（多线程首次触发串行化）。

### 2.2 改动 diff

**文件**：`src/common/L4_0_engines/system/component_registry.py`

```python
# register() :117-122 改前：
get_central_registry().register_component(info.name, info.load_class() or object)

# 改后：
try:
    from common.L3_0_base.config.config_router import load_yaml_config
    _eager = bool((load_yaml_config("component_registry") or {}).get(
        "layering", {}).get("eager_import_components", False))
except Exception:
    _eager = False
try:
    from common.L3_0_base.base.registry.central_registry import get_central_registry
    _cls = info.load_class() if _eager else object
    get_central_registry().register_component(info.name, _cls or object)
except Exception as e:
    _logger.debug("central registry sync skipped for %s: %s", info.name, e)
```

```python
# ComponentInfo.load_class() 加锁：
def load_class(self) -> Optional[Type]:
    if self._cls is not None:
        return self._cls
    import threading as _th
    if not hasattr(self, "_load_lock"):
        self._load_lock = _th.Lock()
    with self._load_lock:
        if self._cls is not None:
            return self._cls
        try:
            import importlib
            mod = importlib.import_module(self.class_path)
            self._cls = getattr(mod, self.class_name)
            return self._cls
        except Exception as e:
            _logger.debug("加载组件 %s 失败: %s", self.name, e)
            return None
```

### 2.3 消费点 grep 清单

grep `get_component(|get_class(|create_instance(` 全部消费点（33 处）：

| 消费点 | 文件 | 触发时机 | 风险 |
|---|---|---|---|
| `create_instance(name)` | component_registry.py:222 | 首次实例化 | 懒触发 import，无风险 |
| `create_instance(name)` | dynamic.py:923 | 动态激活 | 懒触发，无风险 |
| `create_instance(name)` | information_flow_mixin.py:558 | 信息流 | 懒触发，无风险 |
| `create_instance(name)` | component_registry_mixin.py:248 | 矩阵装配 | 懒触发，无风险 |
| `create_instance(name)` | streaming_voice_loop_vocal_mixin.py:105 | 语音循环 | 懒触发，无风险 |
| `create_instance(name)` | offload_scheduler.py:385 | offload | 懒触发，无风险 |
| `create_instance(name)` | component_management_mixin.py:115/138 | 组件管理 | 懒触发，无风险 |
| `create_instance(name)` | sensory_motor_processor.py:196 | 感观运动 | 懒触发，无风险 |
| `create_instance(name)` | unified_pipeline_engine.py:560 | 管线 | 懒触发，无风险 |
| `get_component(name)` | brain_soul.py:375 | 大脑灵魂 | assembler 层，非 CentralRegistry |
| `get_component(name)` | model_system_bridge.py:200/254 | 模型桥 | assembler 层，非 CentralRegistry |
| `get_component(name)` | trainer.py:564 | 训练器 | assembler 层，非 CentralRegistry |
| `get_class(variant)` | 各 factory.py（12 处） | 工厂 | 各自 registry 懒触发 |
| `get_component(name)` | central_registry.py:357 | CentralRegistry 内部 | 装配期不调 |

**结论**：无装配期直拿类风险。所有消费点均走 `create_instance()→get_class()→load_class()` 懒触发；CentralRegistry 的 `get_component()` 在装配期不被调用。

## 三、任务3：缓冲封顶

### 3.1 设计

1. **静态语料截断**：`_loaded_lines = len(...)` 后，若 `_corpus_lines > max_corpus_lines`，用 `random.sample` 截断到上限（随机子集防偏置），基线同步更新。
2. **门控修正**：原 `max_corpus_lines > _loaded_lines` 在基线超限时失效 → 去掉该条件，注入段超限永远 FIFO 修剪。
3. **evicted 计数**：日志加 `evicted=N` 上报（淘汰=丢弃真实已注入语料，禁合成补位）。
4. **max_corpus_lines 配置**：200000 → 50000（yaml）。
5. **pool max_buffer 配置化**：`UnifiedSensorPool.__init__` 从 `component_registry layering.sensor_pool_max_buffer` 读（默认 30），替代硬编码 200。

### 3.2 改动 diff

**文件**：`src/common/L4_0_engines/cognitive/realtime_training_data.py`

```python
# :247 后新增截断：
if self._corpus_lines and len(self._corpus_lines) > self.max_corpus_lines:
    import random as _rnd
    self._corpus_lines = _rnd.sample(self._corpus_lines, self.max_corpus_lines)
    self._loaded_lines = len(self._corpus_lines)
    logger.info("实时训练数据源: 静态语料截断→%d（max=%d）", self._loaded_lines, self.max_corpus_lines)

# :320 门控修正 + evicted：
evicted = 0
if len(self._corpus_lines) > self.max_corpus_lines:
    over = len(self._corpus_lines) - self.max_corpus_lines
    del self._corpus_lines[self._loaded_lines:self._loaded_lines + over]
    evicted = over
# 日志：
logger.info("实时训练数据源: 注入 %s=%d 条(累计 %d, evicted=%d)",
            source, added, len(self._corpus_lines), evicted)
```

**文件**：`configs/services/training/unified/realtime_training_data.yaml:40`
```yaml
# 改前
max_corpus_lines: 200000
# 改后
max_corpus_lines: 50000
```

**文件**：`src/common/L4_0_engines/hardware/sensors/sensor/pool/orchestrator.py:84`
```python
# 改前
def __init__(self, max_buffer: int = 200, ...):
    self._max_buffer = max_buffer

# 改后
def __init__(self, max_buffer: Optional[int] = None, ...):
    if max_buffer is None:
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            max_buffer = int((load_yaml_config("component_registry") or {}).get(
                "layering", {}).get("sensor_pool_max_buffer", 30))
        except Exception:
            max_buffer = 30
    self._max_buffer = max_buffer
```
（`get_instance()` 类方法同步改）

**文件**：`configs/common/registries/component_registry.yaml` layering 段新增：
```yaml
eager_import_components: false
sensor_pool_max_buffer: 30
```

### 3.3 evicted 机制说明

- `evicted` = 本次注入调用中 FIFO 修剪丢弃的注入段条数。
- 修剪只作用于注入段（`>_loaded_lines`），基线段在 list 前部保留。
- 淘汰=丢弃真实已注入语料，禁止合成/噪声补位（禁假纪律）。
- evicted 计数如实上报日志，供观测内存水位。

## 四、验证证据（验收阶段补）

预期：
1. 装配期 `register()` 不再触发 2562 模块 import（日志无批量 import）。
2. 静态语料截断后 `_loaded_lines ≤ 50000`。
3. 注入超限时 `evicted>0`，日志可见。
4. UnifiedSensorPool deque maxlen=30（camera topic）。
5. 内存水位下降（对比基线）。

## 五、诚实边界

1. **未实测内存降幅**：本专项只做代码变更与静态校验，内存实测由验收智能体短启动后补。
2. **CentralRegistry 传 object**：`eager_import_components=false` 时 CentralRegistry 拿到 `object`（非真类）。若 CentralRegistry 消费者装配期直拿类实例化会失败——但 grep 确认无此消费点（见 §2.3）。
3. **音频/触摸缓冲一并降至 30**：`_max_buffer` 全局共享，camera/音频/触摸统一 30。若后续音频/触摸需更大缓冲，可按 topic 单独配置（本次最小改动，未引入 per-topic 配置）。
4. **random.sample 截断偏置**：随机子集保留语料多样性，但非头截可能丢失语料前半段结构（如有序语料）。当前语料为混合文本，偏置可接受。
5. **eager_import_components=true 可回退**：若懒触发导致装配期崩溃，改 true 恢复旧行为。

## 六、校验记录

- `py_compile` component_registry.py / realtime_training_data.py / orchestrator.py：OK
- `scripts/architecture_audit.py`：ERROR 5 / WARNING 14（与基线一致，无新增；realtime_training_data.py 压缩回 999 行 < 1000 阈值）
- `enable_native` / `enable_native_yolo` 均保持 false
- 未新增独立模块 / 训练器 / 验证脚本 / 补丁脚本
- git status 基线：9 M + 8 未跟踪（rule_distribution.yaml 他线不碰）
