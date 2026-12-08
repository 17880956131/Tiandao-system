# P774 matrix 模态生产 randn_fallback 定位修复 + 同步清理对应切片缓存

> 编号：P774（经 `Select-String` 索引实查未占用——最高 P773；P771/P772 他线占用、P773 上轮——本号无冲突按闸门采用）
> 日期：2026-10-18
> 作者：AI 代理（doubao-creative-design 流程外，coding 子线）；生成模型：seedream/代码生成模型（运行时模型版本不可见，诚实不编造）
> 前置缺口：P773 全量 boot 生产核验——`matrix_compact` 生产全程 `randn_fallback`（vision_z 已 real/text_cls 旧码未触发）

---

## 一、背景（P773 诚实缺口）

P767 I1 在 `training_step_mixin.py` 组件训练循环前生产三键（`matrix_compact(256)/vision_z(64)/text_cls(512)`），并打键来源标记。P773 只读生产 boot（PID 25024，04:20 旧码启动跑 3 小时）实证：

- `vision_z = real_visual_features_64d`（step1 起）✅
- `matrix_compact` **全程 `randn_fallback`** ❌（与 P767 探针态 real 结论偏差）
- `text_cls` 全程 `randn_fallback`（旧码 P770 未触发）

即"三柱矩阵模态生产增强"在生产路径下没接上——三柱仍吃 randn 自监督。本任务专治 `matrix_compact`。

---

## 二、任务一：根因定位（证据链）

### 2.1 候选排查与决定性证据

| 候选 | 实查结论 | 证据 |
|------|----------|------|
| ① core 未就绪时序（batch 早于 core init） | **否** | P773 观察到 randn_fallback 贯穿 3 小时/1000+ 步；若是首步时序问题，后期应变 real。全程不变=结构性查找失败，非时序 |
| ② 状态获取接口路径差异 | **部分相关** | `_get_compact_state()` 本身无参数差异（core.py:758 读 `self.state.tensor` 池化）；问题不在接口签名，在**根本没拿到 core 实例** |
| ③ 降级逻辑触发条件 | **命中** | I1 块 L683（旧行号）：`_mc_core is None → _p767_sources["matrix_compact"]="randn_fallback"`。触发条件=查不到 core |
| ④ 生产 batch 组装调用时机 vs core 可用 | **否**（见①） | — |

### 2.2 根因（结构性查找 miss，非时序）

I1 块原查找（training_step_mixin.py 旧 L716-731）只两跳：

1. 扫 `engine._trainable_components` 找带 `_get_compact_state` 的组件；
2. 兜底查 `self._ent_model` 的 4 个属性：`cognitive_matrix / matrix_core / brain_matrix / _matrix_core`。

**两个落点都错：**

- **落点 1 错桶**：`CognitiveMatrixCore` 是脑模型的层（architecture_builder.py: `layers["matrix_core"]=[matrix_core]`），**不是可训练组件**。`_trainable_components` 里装的是三柱（WholeBrainAE/TemporalSubNetwork/LatentPrior）——三者均无 `_get_compact_state`。故循环恒 miss。
- **落点 2 错属性名**：live core 实际挂在 **`brain_soul._core`**（brain_soul.py:103 `self._core = self._build_core_from_config(...)`；post_init_mixin.py:222-223 canonical 通路 `getattr(getattr(self,"brain_soul",None),"_core",None)`）。而兜底查的 4 个属性名**不含 `_core`**，且 `_ent_model`（P758 三实体持有者）也不直接持 core。

→ `_mc_core` 恒为 None → 全程 `randn_fallback`。

**单例死锁佐证**：core.py:98 声明 `_instance=None`，但 `__init__`（L173）从未赋值 `cls._instance=self`——单例是死的，无第二条可达路径。

**探针 vs 生产差异解释**：P767 探针态直接构造/持有 CognitiveMatrixCore 实例调 `_get_compact_state()`，根本没走生产 `engine._trainable_components`/`_ent_model` 属性查找。故探针 real、生产未坐实——这正是 P773"不假装通"挂账的机制层原因。

---

## 三、任务一：修复实施

### 3.1 新增统一解析器 `_p774_resolve_matrix_core(engine)`

在 `training_step_mixin.py` `unified_train_step` 前新增私有方法，按优先级穷尽 live core 合法落点：

1. `engine._trainable_components` 中带 `_get_compact_state` 的组件（保留 P767 原查找——core 未来若注册为组件仍命中）；
2. `self._ent_model` 持有者（**扩属性名含 `_core`**——brain_soul 持 core 于 `._core`）；
3. **`self._resolve_brain_soul()._core`**（canonical，post_init_mixin:222 同款；配置门控 `p774.core_resolve_brain_soul`）；
4. `self._core` 直挂（系统层直接持有时）。

返回 None=不可达（调用方降级 randn+日志，不炸）。

### 3.2 同源查找一并切换

P770 快照注入块、P767 O2 接线、P768 O1/O3 接线三处原本都是同一"只扫 `_trainable_components`"的断裂查找（P773 已观察到 `[P770]启动期快照自动注入完成` 生产行未坐实=同根因），全部切到同一 resolver。

### 3.3 配置化（P363）

`configs/services/training/unified/unified_training.yaml` 新增 `p774` 段：

```yaml
p774:
  core_resolve_brain_soul: true   # false=禁用 brain_soul._core 通路（退回 P767 原两跳，零回归 kill switch）
```

### 3.4 P145 合规

修复进现有 I1 块/既有 mixin 方法，**零独立优化器/零独立 backward/零独立训练器**；组件仍挂统一 Adam；resolver 只读对象引用，mutate 的只是 batch dict。

---

## 四、任务一：实证（tmp/p774_probe.py，清理前留证）

探针复刻生产对象图：真实 `CognitiveMatrixCore` 实例挂 `brain_soul._core`；`_trainable_components`=三柱桩（无 `_get_compact_state`）。

**E1 查找对比（根因复现 + 修复命中）：**
```
OLD (P767 原两跳) hit = False   <-- 生产观察到的 randn_fallback 根因
NEW (_p774_resolve_matrix_core) hit = True
NEW 返回同一 live core = True
```

**E2 real compact vs randn 统计（键来源可区分；core 已 spontaneous_evolve 20 步模拟生产态）：**
```
real compact shape=(1, 256) mean=0.0524 std=0.0524
randn      shape=(1, 256) mean=-0.0406 std=1.0052
|mean_real - mean_randn| = 0.0930 (>>0 可区分)
```

关键判据：real compact 的 **std≈0.05**（mean+std 池化后有界小量级）vs randn std≈1.0——分布显著不同，即键来源 real。与 P767 探针态生产统计方向一致（P767：real mean=0.399/std=0.1041 vs randn mean=0.028/std=0.9991；本探针冷启动演化 20 步量级偏小，std 量级关系一致）。

---

## 五、任务二：同步清理对应切片缓存

### 5.1 清理清单（精确 6 个 .pyc，不扫全库、不误删他线）

| 文件 | 删除的 .pyc |
|------|------------|
| training_step_mixin.py（本线改动） | `L5_1_system/__pycache__/training_step_mixin.cpython-310.pyc` |
| whole_brain_ae.py（柱1） | `L4_1_models/integrations/__pycache__/whole_brain_ae.cpython-310.pyc` |
| temporal_sub_network.py（柱2） | `L4_1_models/integrations/__pycache__/temporal_sub_network.cpython-310.pyc` |
| latent_prior.py（柱3） | `L4_1_models/integrations/__pycache__/latent_prior.cpython-310.pyc` |
| consciousness_feedback_mixin.py（意识反馈） | `L4_1_models/matrix/__pycache__/consciousness_feedback_mixin.cpython-310.pyc` |
| matrix_e2e_consciousness_mixin.py（P752 恢复） | `L4_1_models/matrix/__pycache__/matrix_e2e_consciousness_mixin.cpython-310.pyc` |

边界：仅删本线/三柱切片对应的 6 个 `.pyc` 文件本身，**未删整个 `__pycache__` 目录**，未扫全库，未碰他线在途文件。

### 5.2 清理后复验

- `py_compile` 6 文件全过 ✅
- `pytest tests/common/test_matrix_consumers.py` = **7 passed in 19.60s** ✅（与基线一致）
- 探针在缓存清理后重跑仍 PASS（E1/E2 数值同上，非旧字节码误报）✅

---

## 六、约束合规

- **P145**：修复进既有 I1/mixin，无独立 optimizer/backward/trainer；三柱仍 BaseTrainableComponent 挂统一 Adam。
- **P363**：降级/时序开关 `p774.core_resolve_brain_soul` 进 yaml，走 config_router。
- **P360 根目录白名单**：探针放 `tmp/`，完成后清理；未建表外目录。
- **探针 tmp/**：`tmp/p774_probe.py`，留证后删除。
- **他线产物只读**：生产 boot PID 35060（P771 探针 boot，13.1GB）未杀未动；本线仅改 `training_step_mixin.py` + `unified_training.yaml`。

---

## 七、诚实边界

1. **根因是结构性查找 miss（非时序）**：live core 挂 `brain_soul._core`，I1 原查找两个落点都错。修复=补全查找通路，未硬塞时序等待。
2. **实证是组件级对象图探针，非全量 boot**：复刻生产对象图（brain_soul._core 持真实 core）证明 resolver 命中，但未跑全量 `start.py` boot（PID 锁他线占用）。生产 boot 重启后应观察 `[P767] 三柱接回键生产` 日志 `matrix_compact=real`——这是待重启核验项，不假装生产已坐实。
3. **real compact std 量级**：本探针冷启动演化 20 步 std≈0.05，P767 生产观察 std≈0.10；量级方向一致（远小于 randn std≈1.0），但具体数值随 core 演化深度变化，不做精确断言。
4. **缓存清理范围**：仅 6 个本线/三柱切片 .pyc，边界如上，未扫全库。
5. **`text_cls` 不在本任务范围**：仍待生产 hub 前向坐实（P770 任务二）。
6. **生成模型版本号运行时不可见**，不编造。

---

## 八、待重启核验清单（交下一线/MainAgent）

- [ ] boot 日志 `[P767] 三柱接回键生产` 出现 `matrix_compact=real`（而非 randn_fallback）
- [ ] `[P770] 启动期快照自动注入完成` 生产行坐实（同根因修复后应触发）
- [ ] `[P767] O2接线` / `[P768] O1/O3接线` 生产行出现（同根因修复）
- [ ] pytest test_matrix_consumers 仍 7 passed
