# 子系统统一抽象提取方案

> **状态**: 🟢 已完成（2026-07-06 验收，主类基类接入率 100%）
> **版本**: v2.0
> **日期**: 2026-06-26（原始） / 2026-07-06（完成收尾）

---

## 完成总览（v2.0 补记 · 2026-07-06）

| Layer | 目标 | 状态 | 实测 |
|-------|------|------|------|
| Layer 1 数据类统一 | Result/Config 改 `@dataclass` | ✅ 完成 | 各 Result 类已用 `@dataclass` |
| Layer 2 Mixin 提取 | ReportMixin/统计接口 | ✅ 完成 | `common.L3_0_base` 基类家族已提供 |
| Layer 3 接入 BaseModule | 19+ 主类继承基类 | ✅ 完成 | 24 个主类，接入率 **100%** |
| Layer 4 删除重复样板 | 消除手写 logger/config/stats | ✅ 完成 | 统一由 `BaseModule.__init__` 提供 |
| Layer 5 目录归位 | 迁移到子系统目录 | ✅ 完成 | 全部落位 `src/systems/tianX/` |

**基类家族落地**（比原计划更细分）：
- `BaseModule` — 通用模块基类（logger/config/stats/lifecycle）
- `BaseSecurityModule` — 安全类主类（TianbingArmy/TiandunShield/TianmaoSpear/TianlaoPrison）
- `BaseBusinessSystem` — 11 个 C4 系统入口类（TianwangSystem 等）
- `BaseDataProcessor` — 数据处理类（TianJieScanner）
- `BaseStatefulMixin` / `BaseEntityManager` — 有状态实体 + 实体管理器（WorkTask/TianbingAgent）

**验收命令**（AST 扫描全部 C4 系统主类基类继承）：
```
主类总数: 24 / 未接入基类: 0 / 接入率: 100.0%
```

---

## 一、问题

19 个子系统模块文件、57 个类，**零个继承 BaseModule**。每个模块各自发明：

| 重复模式 | 出现次数 | 应该用 |
|---------|---------|-------|
| `get_statistics()` 各自手写 | 11 个文件 | `BaseModule.get_stats()` |
| `get_xxx_report()` 8 种命名 | 8 个方法 | 统一 `get_report()` |
| `to_dict()` 各自手写 | 11 个文件 | `StepResult.to_dict()` 模式或 dataclass |
| `logger` 各自初始化 | 19 个文件 | `BaseModule.__init__()` |
| `__init__` + 配置 各自写 | 19 个文件 | `BaseModule.__init__(name, config)` |
| 生命周期管理 | 0 个文件有 | `BaseModule.initialize()/shutdown()/reset()` |

---

## 二、现有基类可复用分析

`tiandao.L3_0_foundation/` 已有一套基类体系，子系统完全没接入：

```
已有基类                    子系统是否使用    能否直接用
─────────────────────       ────────────    ─────────
BaseModule                   ❌ 0/19          ✅ 直接用 (提供 logger/config/stats/lifecycle)
ModuleStats                  ❌               ✅ 直接用 (已提供 call_count/error_count/avg_time)
LazyInitMixin                ❌               ✅ 直接用 (dream_bridge 有 lazy_init 模式)
HistoryMixin                 ❌               ✅ 直接用 (多个模块有记录历史需求)
StepContext / StepResult     ❌               ✅ Result 用 dataclass 模式
StageOutput                  ❌               ⚠️ 管道类可用
BaseStage                    ❌               ⚠️ neuro_guard/neuro_tianwang 可用
BasePerception               ❌               ⚠️ neuro_tianwang 可用
BaseEnsemble                 ❌               ⚠️ 安全编排可用
ModuleMixin                  ❌               ✅ 横切关注点用 Mixin
```

**结论**: 不需要新造基类。现有 `BaseModule` 已经覆盖 80% 的需求，缺的部分用 Mixin 补充。

---

## 三、分层提取方案（从底向上）

### Layer 1: 数据类统一（最底层，零依赖）

**目标**: 消除 11 个 `to_dict()` 重复，统一 Result/Config 数据类。

**现状**: 10 个 Result 类全是手写的 `dict` 返回，没有统一格式。

```
PonytailFilterResult.to_dict()      → 手写 dict
TaskPlan.to_dict()                  → 手写 dict
ExecutionTrace.to_dict()            → 手写 dict
SmolvmExecutionResult.to_dict()     → 手写 dict
SmolvmPackResult.to_dict()          → 手写 dict
ChamberExecutionResult.to_dict()    → 手写 dict
Offender.to_dict()                  → 手写 dict
TianbingAgent.to_dict()             → 手写 dict
CognitiveAnomaly.to_dict()          → 手写 dict
VisualizerConfig.to_dict()          → 手写 dict
```

**方案**: 不新建基类。把现有 10 个 Result 类从手写 `to_dict()` 改为 `@dataclass`，利用 `dataclasses.asdict()` 自动序列化。只有 `VisualizerConfig` 需要 `from_dict()` 反序列化，加一个类方法即可。

**改动量**: 每个文件 ~5 行修改（去掉手写 `to_dict`，加 `@dataclass` 装饰器）。

---

### Layer 2: Mixin 提取（工具层，依赖 Layer 1）

**目标**: 消除 `get_statistics()` 和 `get_xxx_report()` 的重复。

#### 2a: ReportMixin — 统一报告接口

```
当前 8 种命名:
  get_execution_report()  get_security_report()
  get_spear_report()      get_shield_report()
  get_orchestra_report()   get_detector_report()
  get_response_report()    get_guard_report()

提取为:
  class ReportMixin(ModuleMixin):
      def get_report(self) -> Dict[str, Any]:
          # 收集所有内部状态，返回统一报告
```

**文件**: `tiandao/L3_0_foundation/base_report.py` (~40 行)

**子类用法**:
```python
class TianlaoIsolationChamber(BaseModule, ReportMixin):
    # get_report() 自动可用
    # 子类可重写 _collect_report_data() 添加子系统特有字段
```

#### 2b: StatisticsMixin — 统一统计接口（可选）

如果子系统的 `get_statistics()` 格式比 `ModuleStats` 更丰富（包含子系统特有指标），可以扩展：

```python
class StatisticsMixin(ModuleMixin):
    def get_statistics(self) -> Dict[str, Any]:
        base = asdict(self.get_stats())  # 来自 BaseModule
        base.update(self._subsystem_stats())  # 子系统特有
        return base

    def _subsystem_stats(self) -> Dict[str, Any]:
        return {}  # 子类重写
```

**但首选方案**: 直接用 `BaseModule.get_stats()` + `_track_call()`，不改名。子系统已有的 `get_statistics()` 调用方逐步迁移到 `get_stats()`。

---

### Layer 3: 子系统模块接入 BaseModule（基类层，依赖 Layer 1-2）

**目标**: 19 个主类全部继承 `BaseModule`，消除 19 份重复的 `__init__` + `logger` + `config`。

**改动模式** (以天工为例):

```python
# ❌ 改前 (各自发明)
class TiangongPonytailFilter:
    def __init__(self, config=None):
        self._config = config or {}
        self.logger = logging.getLogger(__name__)
        self._stats = {...}  # 自己维护统计

    def get_statistics(self):
        return {"filter_count": self._filter_count, ...}  # 自己写

# ✅ 改后 (继承 BaseModule)
class TiangongPonytailFilter(BaseModule):
    def __init__(self, config=None):
        super().__init__(name="tiangong_ponytail", config=config)
        # BaseModule 自动提供: self.name, self.logger, self.config, self._stats

    def get_statistics(self):
        base = asdict(self.get_stats())  # 来自 BaseModule
        base["filter_count"] = self._filter_count  # 天工特有
        return base
```

**逐文件改动清单**:

| 文件 | 当前基类 | 改为 | 关键变化 |
|------|---------|------|---------|
| `tiangong_ponytail_filter.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `tiangong_duix_plugin.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `manus_tiangong_executor.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `work_monitor.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `neuro_tianwang.py` | 无 | `BaseModule, ReportMixin` | 删除手写 logger/config |
| `tianwang_mcp_gateway.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `tianbing_vm_orchestrator.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `smolvm_sandbox_adapter.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `tianlao_isolation_chamber.py` | 无 | `BaseModule, ReportMixin` | 删除手写 logger/config/stats |
| `tianlao_memory_bridge.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `tianlao_dream_bridge.py` | 无 | `BaseModule, LazyInitMixin` | 删除手写 logger + 用 LazyInitMixin |
| `_shield.py` | 无 | `BaseModule` | 删除手写 logger |
| `tiandao_security_orchestra.py` | 无 | 拆分后各部分分别继承 | 拆分 + 继承 |
| `attack_surface_defense.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |
| `ai_virus_defense.py` | 无 | `BaseModule, ReportMixin` | 删除手写 logger/config/stats |
| `neuro_guard.py` | 无 | `BaseModule, ReportMixin` | 删除手写 logger |
| `visualizer_plugin.py` | `abc.ABC` | `BaseModule` | ABC→BaseModule |
| `recursive_safety_guard.py` | 无 | `BaseModule, ReportMixin` | 删除手写 logger/config/stats |
| `tian_jie_scanner.py` | 无 | `BaseModule` | 删除手写 logger/config/stats |

---

### Layer 4: 模块层 — 子系统只保留差异逻辑

**目标**: 每个 `__init__` 中的重复样板代码全部删除。

**以天工为例的完整对比**:

```python
# 改前: TiangongPonytailFilter.__init__ (约 40 行)
def __init__(self, config=None):
    self._config = config or {}
    self.logger = logging.getLogger(__name__)
    self._filter_count = 0
    self._total_filter_count = 0
    self._cache = {}
    self._history = []
    self._stats = {
        "total": 0, "passthrough": 0, "filtered": 0,
        "avg_reduction_pct": 0.0
    }

# 改后: 只有天工特有逻辑 (约 15 行)
def __init__(self, config=None):
    super().__init__(name="tiangong_ponytail", config=config)
    self._filter_count = 0
    self._total_filter_count = 0
    self._cache = {}
    self._history = []  # 可用 HistoryMixin 替代
```

**以天眼为例的完整对比**:

```python
# 改前: NeuroGuard.__init__ (约 30 行)
def __init__(self):
    self.logger = logging.getLogger(__name__)
    self._flow = None
    self._safety = None
    self._monitor = None
    self._iit = None
    self._trajectory_history = deque(maxlen=200)
    ...

# 改后 (约 15 行)
def __init__(self, config=None):
    super().__init__(name="tianyan_neuro_guard", config=config)
    self._flow = None
    self._safety = None
    self._monitor = None
    self._iit = None
    self._trajectory_history = deque(maxlen=200)
```

---

### Layer 5: 应用层 — 子系统目录归位

**前置条件**: Layer 1-4 全部完成并验证通过。

到这一步才执行文件迁移（SUBSYSTEM_RELOCATION_PLAN.md 中的方案），每个文件已经接入统一基类，搬到哪里都不会破坏结构。

---

## 四、提取顺序与依赖图

```
Layer 1 (数据类统一)
  │     无依赖，最先做
  │     改动: 10 个 Result 类 → @dataclass + asdict()
  │     新建: 无
  │
  ↓
Layer 2 (Mixin 提取)
  │     依赖: Layer 1 的 dataclass 模式
  │     改动: 无 (新文件)
  │     新建: L3_0_foundation/base_report.py (~40 行)
  │
  ↓
Layer 3 (接入 BaseModule)
  │     依赖: Layer 1 + Layer 2
  │     改动: 19 个文件
  │     新建: 无
  │
  ↓
Layer 4 (删除重复样板)
  │     依赖: Layer 3
  │     改动: 19 个文件的 __init__ + get_statistics + get_xxx_report
  │     新建: 无
  │
  ↓
Layer 5 (目录迁移)
        依赖: Layer 1-4 全部验证通过
        改动: 文件迁移到子系统目录
```

---

## 五、预估改动量

| Layer | 新建文件 | 修改文件 | 删除行数 | 净减少 |
|-------|---------|---------|---------|-------|
| Layer 1 | 0 | 10 | ~100 | ~50 |
| Layer 2 | 1 (~40行) | 0 | 0 | +40 |
| Layer 3 | 0 | 19 | ~100 | ~60 |
| Layer 4 | 0 | 19 | ~300 | ~300 |
| **合计** | **1** | **~20** | **~500** | **~270** |

---

## 六、验证检查点

每个 Layer 完成后必须通过:

```bash
# Layer 1 完成后
python -m py_compile <改动的文件>  # 语法检查

# Layer 2 完成后
python -c "from tiandao.L3_0_foundation.base_report import ReportMixin; print('OK')"

# Layer 3 完成后
python -c "
from tiandao.L4_0_engines.desktop.tiangong_ponytail_filter import TiangongPonytailFilter
f = TiangongPonytailFilter()
assert f.name == 'tiangong_ponytail'
assert f.logger is not None
print('OK')
"

# Layer 4 完成后
python scripts/verify_integration.py

# 全部完成后
python -c "
from tiandao.L3_0_foundation.base_module import BaseModule
from tiandao.L3_0_foundation.base_report import ReportMixin
import ast, os

# 验证所有子系统模块都继承了 BaseModule
modules = [...]  # 19 个文件
for m in modules:
    with open(m) as f:
        tree = ast.parse(f.read())
    has_base = any(
        'BaseModule' in ast.dump(n) or 'ReportMixin' in ast.dump(n)
        for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
    )
    assert has_base, f'{m} 未继承 BaseModule'
print('ALL OK')
"
```

---

## 七、注意事项

1. **不改变外部接口**: `get_statistics()` 暂时保留为兼容别名，内部调用 `get_stats()`
2. **不改变功能逻辑**: 每层只提取结构，不改业务代码
3. **渐进式**: 每层做完验证通过再做下一层，不跳层
4. **四合一文件 (`tiandao_security_orchestra.py`)**: 先拆分到四个子系统，再各自接入 BaseModule
