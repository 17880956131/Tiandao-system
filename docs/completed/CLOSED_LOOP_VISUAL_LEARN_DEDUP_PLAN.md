# ClosedLoopVisualLearn 概念去重与归层专项方案

> 规则 O（禁止越级导入）收尾专项 · 对应 [AGENT_RULES.md](../../.trae/rules/AGENT_RULES.md) 待处理债
> 关联 [PYRAMID_DEPOSITION_ARCHITECTURE.md 第 11.7 节](../design/PYRAMID_DEPOSITION_ARCHITECTURE.md)
> 状态：✅ **已完成（2026-07-08）** — 越级导入 INFO 归零，`verify_integration` ALL CHECKS PASSED

---

## 1. 背景与一次自我纠错

规则 O 越级导入基线清零后，剩余 1 处 INFO 容错反向依赖：

```
common/L4_0_engines/world/embodied/learn/loop.py (L4)
    → common.L5_0_core.vision.cognitive.closed_loop (L5)  [函数内延迟导入]
```

**早期判断有误，本文档予以纠正**：此前曾把该问题描述为「embodied loop 自身重复实现了同一闭环」。经逐行核实，事实并非如此：

- `EmbodiedLearnLoop`（[loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/world/embodied/learn/loop.py)，411 行）是一个**步骤编排器**（SEE_DETECT → COG_BRIDGE → VERIFY_LEARN → WEB_LEARN），它在 `_step_verify_learn` 中通过 `self._closed_loop.process_frame()` **委托**给 `ClosedLoopVisualLearn`，并未重复实现三源对齐逻辑。
- **真正的重复**是：`ClosedLoopVisualLearn` 这个 790 行引擎**存在两份物理拷贝**（L4 一份 + L5 一份）。

---

## 2. 现状全景（证据）

### 2.1 三个相关文件

| 文件 | 行数 | 角色 | 关键事实 |
|------|:---:|------|----------|
| [L4 world/embodied/learn/loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/world/embodied/learn/loop.py) | 411 | `EmbodiedLearnLoop` 步骤编排器 | 消费方，委托调用引擎；**非重复实现** |
| [L5 vision/cognitive/closed_loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L5_0_core/vision/cognitive/closed_loop.py) | 790 | `ClosedLoopVisualLearn` 引擎 · **存活拷贝** | MD5 `4E1F4A3B…`；3 个辅助类继承 `BaseModule`；被 embodied loop 导入 + 多个 `__init__` re-export |
| [L4 vision/core/visual/cognitive/closed/loop.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/core/visual/cognitive/closed/loop.py) | 790 | `ClosedLoopVisualLearn` 引擎 · **死拷贝** | MD5 `142731BB…`；**0 个 importer**；辅助类未继承 `BaseModule`；路径深嵌（违反规则 L） |

两份 790 行拷贝仅有两处差异：
1. `TriSourceAligner` / `DiscrepancyDetector` / `AdaptiveCorrectionEngine` 三个辅助类的基类（L5 拷贝继承 `BaseModule`，L4 死拷贝未继承）；
2. 内部懒加载指向各自层的 `YOLOVisionChain` / `VisualToCognitiveBridge`。

### 2.2 引擎的真实依赖，全部在 L4 / L3

| 依赖 | 规范真身位置 | 消费者数 | 判定 |
|------|-------------|:---:|------|
| `YOLOVisionChain` | **L4** [vision/yolo/vision/chain.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/vision/yolo/vision/chain.py) | ~7 实时消费者 | L4 规范；L5 `yolo/chain_pipeline.py` 仅被 L5 自身 `__init__`/死拷贝引用 |
| `VisualToCognitiveBridge` | **L4** [cognitive/integrations/variants/visual.py](file:///c:/Users/17880/Desktop/Tiandao-system/src/common/L4_0_engines/cognitive/integrations/variants/visual.py) | ~4 实时消费者 | L4 规范；L5 `cognitive/bridge_pipeline.py` **自身即从 L4 那份 re-import** |
| `KnowledgeGraph` | **L3** `L3_0_base/models_cognitive/kg/graph.py` | — | 基类层，任意上层可用 |
| `RealWebFetcher` | **L3** `L3_0_base/models_cognitive/web_fetcher/real.py` | — | 基类层，任意上层可用 |

### 2.3 结论

`ClosedLoopVisualLearn` 的**全部真实依赖都在 L4 或 L3**（无一在 L5）。因此按石蕊测试（[PYRAMID 第 4.0 节](../design/PYRAMID_DEPOSITION_ARCHITECTURE.md)），**这个引擎本就应归属 L4**。当前 L5 存活拷贝是错放，L4 死拷贝位置深嵌但依赖指向正确。

> 归入 PYRAMID 第 11.7.1 节判据的**情况①**：目标其实是引擎逻辑、被误放在 L5 → 下沉 L4。

---

## 3. 目标架构

```
唯一规范实现（L4）
  common/L4_0_engines/vision/cognitive/closed_loop.py
    class ClosedLoopVisualLearn(BaseModule)         ← 引擎真身，继承 BaseModule
    + TriSourceAligner / DiscrepancyDetector / AdaptiveCorrectionEngine（均继承 BaseModule）
    内部懒加载 → L4 YOLOVisionChain / L4 VisualToCognitiveBridge

向后兼容桥接（L5）
  common/L5_0_core/vision/cognitive/closed_loop.py
    re-export 壳 → from common.L4_0_engines.vision.cognitive.closed_loop import *

消费方（L4，改为本地导入）
  world/embodied/learn/loop.py  →  from common.L4_0_engines.vision.cognitive.closed_loop import ClosedLoopVisualLearn

死拷贝（删除）
  vision/core/visual/cognitive/closed/loop.py  →  DELETE（0 引用 + 深嵌违规 + 孤儿类）
```

达成后：embodied loop 的 L4→L5 反向依赖**彻底消除**（不再是 INFO 容错，而是 L4→L4 本地依赖），越级导入 INFO 归零。

---

## 4. 执行步骤（分阶段，逐步可验证）

沿用 [PYRAMID 第 11.2 节 SOP](../design/PYRAMID_DEPOSITION_ARCHITECTURE.md)：下沉 + re-export 桥接。

### Phase 1：确立 L4 规范实现
- [x] 以 **L5 存活拷贝**（含 `BaseModule` 继承，质量更高）为基准，落到 `L4_0_engines/vision/cognitive/closed_loop.py`
- [x] 将内部懒加载 import 改为指向 L4 规范依赖：`vision.yolo.vision.chain` / `cognitive.integrations.variants.visual`
- [x] `python -m py_compile` 校验
- [x] `configs` GLOB 无关（Python 项目无需 CMake reconfigure）

### Phase 2：L5 转 re-export 桥接壳
- [x] `L5_0_core/vision/cognitive/closed_loop.py` 全文替换为 re-export 壳（docstring 含「re-export / 桥接 / 向后兼容」关键词，供检测器跳过）
- [x] 保留全部对外符号：`ClosedLoopVisualLearn` / `TriSourceAligner` / `DiscrepancyDetector` / `AdaptiveCorrectionEngine` / `AlignedSource` / `Discrepancy` / `ClosedLoopResult` / `DiscrepancyType` / `CorrectionAction` / `create_closed_loop` / `demo_apple_scenario`
- [x] 核对 L5 `vision/__init__.py`、`vision/cognitive/__init__.py`、`L5_2_services/core/imports` 的 re-export 映射仍可解析（经桥接壳穿透，同类对象校验通过）

### Phase 3：消费方改本地导入
- [x] `world/embodied/learn/loop.py` 改为 `from common.L4_0_engines.vision.cognitive.closed_loop import ClosedLoopVisualLearn`；就近注释更新为「L4→L4 本地依赖」

### Phase 4：清理死拷贝
- [x] 删除 `vision/core/visual/cognitive/closed/loop.py`（复核确 0 引用；`closed/__init__.py` 为空一并删除）
- [x] 整条空目录链 `vision/core/visual/`（仅含该死拷贝 + pyc 缓存）按规则 L 一并清理

### Phase 5：检测器归零
- [x] `_scan_jump_imports.py` 复扫：CRITICAL 0 / WARNING 0 / **INFO 0**

---

## 5. 验收标准

| 项 | 通过标准 |
|----|----------|
| 越级导入 CRITICAL / WARNING / INFO | 0 / 0 / 0 |
| `ClosedLoopVisualLearn` 物理拷贝数 | 1（L4 规范 + L5 桥接壳，桥接壳不算独立实现） |
| L4 规范可导入 | `from common.L4_0_engines.vision.cognitive.closed_loop import ClosedLoopVisualLearn` 成功 |
| L5 桥接穿透 | `from common.L5_0_core.vision.cognitive.closed_loop import ClosedLoopVisualLearn` 与 L4 为同一类对象 |
| embodied loop | 无 L4→L5 反向依赖 |
| 集成验证 | `verify_integration.py` → ALL CHECKS PASSED |
| 孤儿类 | 死拷贝删除后，`check_orphan_classes.py` 无新增孤儿 |

---

## 6. 验证命令

```powershell
# 语法与可达性
python -m py_compile src\common\L4_0_engines\vision\cognitive\closed_loop.py src\common\L5_0_core\vision\cognitive\closed_loop.py

# 同一类对象校验（桥接穿透）
python -c "import sys; sys.path.insert(0,'src'); from common.L4_0_engines.vision.cognitive.closed_loop import ClosedLoopVisualLearn as A; from common.L5_0_core.vision.cognitive.closed_loop import ClosedLoopVisualLearn as B; print('same class:', A is B)"

# 越级导入基线
python scripts\_scan_jump_imports.py

# 集成验证
python scripts\verify_integration.py
```

---

## 7. 风险与回滚

| 风险 | 缓解 |
|------|------|
| L5 `__init__` / `L5_2_services.core.imports` re-export 映射断裂 | Phase 2 后立即跑同一类对象校验 + verify_integration |
| `YOLOVisionChain` / `VisualToCognitiveBridge` 的 L4/L5 双拷贝也需归并 | **本方案不处理这两对拷贝**，仅将引擎懒加载指向 L4 真身；两对拷贝的归并另立专项，避免一次改动面过大 |
| 死拷贝删除误伤 | 删除前二次 grep 确认 0 引用；改动经 git 跟踪，可单文件回退 |

**回滚**：所有改动经 git 跟踪，任一 Phase 失败即 `git checkout` 该 Phase 涉及文件。

---

## 8. 范围边界（本专项明确不做）

- ❌ 不归并 `YOLOVisionChain` L4/L5 双拷贝（另立专项）
- ❌ 不归并 `VisualToCognitiveBridge` L4/L5 双拷贝（另立专项）
- ❌ 不重构 `EmbodiedLearnLoop` 的步骤编排逻辑（它职责清晰、无重复）
- ❌ 不新增功能，仅做归层去重（遵循用户规则：禁止模拟/重复实现，直接优化现有）

---

## 9. 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.1 | 2026-07-08 | **执行完成**：L4 规范实现落于 `L4_0_engines/vision/cognitive/closed_loop.py`（懒加载指向 L4 YOLOVisionChain/VisualToCognitiveBridge）；L5 `closed_loop.py` 转 re-export 桥接壳（同类对象校验 `A is B` 通过）；embodied loop 改 L4 本地导入；删除零引用死拷贝及整条空目录链 `vision/core/visual/`。验收：越级导入 CRITICAL 0 / WARNING 0 / **INFO 0**；`verify_integration` ALL CHECKS PASSED（含 orphan/dup_sig/dup_func 全绿） |
| v1.0 | 2026-07-08 | 初始方案：基于逐行证据核实（MD5 比对 + 引用计数 + 依赖真身定位），纠正「embodied loop 重复实现」的早期误判，确立「引擎真身归 L4、L5 转桥接、删除死拷贝」的去重方向；明确范围边界与验收标准 |
