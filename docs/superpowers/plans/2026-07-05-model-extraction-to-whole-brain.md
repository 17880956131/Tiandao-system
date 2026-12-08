# 三才四层迁移 — 模型抽出试点 实施方案

> **For agentic workers:** 本方案按"小步试点 + 每步验证"编写。每个 Step 是一个 2-5 分钟的独立动作，步骤用 `- [ ]` 复选框跟踪。执行任何一步后必须运行该步的验证命令并确认预期输出，绿了才进入下一步；红了立即用该 Task 的回滚命令还原。

**Goal:** 把散落在 `common/L4_1_models/` 与 `systems/tiandao/L4_1_models/` 的"模型架构"抽进专用模型层 `whole_brain/`，使"模型是什么"能被目录结构明确表达；共享层 `common/` 只留通用零件，`tiandao/` 只做调度装配。

**Architecture（三才四层，源自 TRINITY_ARCHITECTURE_MIGRATION_PLAN.md）：**
```
子系统(第4层) → tiandao(第3层,魄/调度) → whole_brain(第2层,魂/模型) → common(第1层,foundation/零件)
严格单向依赖：whole_brain 不依赖 tiandao；所有人依赖 common；common 不依赖任何人
```
- **common/**（foundation，造零件）：L0 适配 / L1 定义 / L2 工具 / L3 基类 / L4 通用组件
- **whole_brain/**（魂，搭积木）：matrix 核心 / hilbert / quantum / dream 等**模型架构** + assembler 组装 + configs 配置
- **tiandao/**（魄，开工厂）：engines / core / system / services，与 11 子系统平级的装配调度层

**Tech Stack:** Python 3.10；无 torch 强依赖（numpy 为主）；配置驱动装配（`configs/cognitive_matrix_assembly.yaml` + `whole_brain/assembler/brain_registry.py`）；PowerShell 7 环境；`$env:PYTHONPATH="src"`。

**当前迁移完成度（实测）：** foundation 抽取 ~已完成 L0-L3；`whole_brain/` 仅 7 文件（空壳，模型未入驻）；`tiandao/` 仍是 1962 文件的巨型单体。本方案只做**模型入驻 whole_brain 的试点**（Phase 0-A），后续 Phase B-E 给出同方法论的路线图，不在本次执行。

---

## 关键事实（执行前必读）

| 事实 | 值 |
|------|-----|
| 真权威装配配置 | `configs/cognitive_matrix_assembly.yaml` |
| 配置消费者 | `src/whole_brain/assembler/brain_registry.py`（`_CONFIG_PATH` = 模块上溯3层 + `configs/`） |
| 主模型当前位置 | `src/common/L4_1_models/matrix/core.py` → 类 `CognitiveMatrixCore` |
| matrix 被引用 | 4 个 .py 文件 + 配置 4 处（line 23/65/249/322） |
| 全链路验证脚本 | `scripts/_test_sys_init.py`（期望 `brain=69 regions=70`，11 阶段 7 活跃） |
| 编译健康基线 | 2948 文件 0 语法错误（本方案任何一步后须保持 0） |
| 核心注入点 | `system_orchestrator.py` 的 `_phase_core_init` 中 `from common.L4_1_models.matrix.core import CognitiveMatrixCore` |

**已知陈旧配置（Phase 0 修复目标，实测 ModuleNotFoundError）：**
- `common.L4_1_models.perception.touch.touch_encoder` → 应为 `perception.touch.encoder`
- `common.L4_1_models.neural.subspace.universal_subspace` → 应为 `neural.subspace.universal`
- `common.L4_1_models.neural.learning.stdp_learning` → 应为 `neural.learning.stdp`
- `common.L4_1_models.snn.component_set.lif_neurons` → 应为 `snn.component_set.variants.lif_neurons`

---

## 文件结构（本次试点触及）

- 新建：`src/whole_brain/core/`（模型层核心目录，接收 matrix）
- 移动：`src/common/L4_1_models/matrix/` → `src/whole_brain/core/matrix/`
- 修改：`configs/cognitive_matrix_assembly.yaml`（class_path 重指向 + 陈旧路径修复）
- 修改：引用 `common.L4_1_models.matrix` 的 4 个 .py 文件
- 修改：`src/whole_brain/__init__.py`、新建 `src/whole_brain/core/__init__.py`
- 验证脚手架（新建，验证后删除）：`scripts/_verify_migration.py`

---

## Phase 0：前置准备（零风险，纯配置 + 脚手架）

### Task 0.1：建立可复用的迁移验证脚手架

**Files:**
- Create: `scripts/_verify_migration.py`

- [ ] **Step 1：写验证脚本**

```python
# scripts/_verify_migration.py
"""迁移验证脚手架：编译扫描 + 关键模块导入 + 全链路冒烟"""
import os, sys, py_compile, importlib, warnings
warnings.filterwarnings('ignore')
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
sys.path.insert(0, 'src')

def compile_scan():
    total, errs = 0, []
    for root, dirs, files in os.walk('src'):
        dirs[:] = [d for d in dirs if d not in {'__pycache__', '.git'}]
        for f in files:
            if f.endswith('.py'):
                total += 1
                fp = os.path.join(root, f)
                try:
                    py_compile.compile(fp, doraise=True)
                except py_compile.PyCompileError as e:
                    errs.append((fp, str(e)[:100]))
    return total, errs

def import_check(mods):
    ok, fail = 0, []
    for m in mods:
        try:
            importlib.import_module(m); ok += 1
        except Exception as e:
            fail.append((m, '%s: %s' % (type(e).__name__, str(e)[:80])))
    return ok, fail

if __name__ == '__main__':
    mods = sys.argv[1:] if len(sys.argv) > 1 else []
    total, errs = compile_scan()
    print('编译: %d 文件, %d 错误' % (total, len(errs)))
    for fp, e in errs[:20]:
        print('  ERR %s | %s' % (fp.replace('src\\\\',''), e))
    if mods:
        ok, fail = import_check(mods)
        print('导入: %d OK, %d FAIL' % (ok, len(fail)))
        for m, e in fail:
            print('  FAIL %s -> %s' % (m, e))
```

- [ ] **Step 2：运行基线扫描，确认起点干净**

Run: `$env:PYTHONPATH="src"; python scripts\_verify_migration.py`
Expected: `编译: 2948 文件, 0 错误`

- [ ] **Step 3：提交脚手架**

```bash
git add scripts/_verify_migration.py
git commit -m "chore: add migration verification harness"
```

### Task 0.2：修复真配置中 4 条陈旧 class_path

**Files:**
- Modify: `configs/cognitive_matrix_assembly.yaml`

- [ ] **Step 1：逐条替换（精确字符串）**

在 `configs/cognitive_matrix_assembly.yaml` 中做 4 处替换：
```
common.L4_1_models.perception.touch.touch_encoder      → common.L4_1_models.perception.touch.encoder
common.L4_1_models.neural.subspace.universal_subspace  → common.L4_1_models.neural.subspace.universal
common.L4_1_models.neural.learning.stdp_learning       → common.L4_1_models.neural.learning.stdp
common.L4_1_models.snn.component_set.lif_neurons       → common.L4_1_models.snn.component_set.variants.lif_neurons
```

- [ ] **Step 2：验证 4 条路径均可导入**

Run: `$env:PYTHONPATH="src"; python scripts\_verify_migration.py common.L4_1_models.perception.touch.encoder common.L4_1_models.neural.subspace.universal common.L4_1_models.neural.learning.stdp common.L4_1_models.snn.component_set.variants.lif_neurons`
Expected: `编译: 2948 文件, 0 错误` 且 `导入: 4 OK, 0 FAIL`

- [ ] **Step 3：跑全链路，确认组件加载警告减少、脑区数不降**

Run: `$env:PYTHONPATH="src"; python scripts\_test_sys_init.py 2>&1 | Select-String -Pattern "\[OK|brain=|stages=|active="`
Expected: `[OK] core_init ... brain=69 regions=70`；`tick 0: stages=11 active=7`

- [ ] **Step 4：提交**

```bash
git add configs/cognitive_matrix_assembly.yaml
git commit -m "fix: sync stale class_path in cognitive_matrix_assembly.yaml"
```

---

## Phase A：主模型 matrix 入驻 whole_brain（试点核心）

> 目标：`common/L4_1_models/matrix/` → `whole_brain/core/matrix/`。这是最小自包含模型单元（引用面仅 4 文件 + 配置 4 处），验证"模型抽出"链路可行后再推广到 hilbert/quantum/dream。

### Task A.1：创建 whole_brain/core/ 目标目录

**Files:**
- Create: `src/whole_brain/core/__init__.py`

- [ ] **Step 1：建目录与空 __init__**

```python
# src/whole_brain/core/__init__.py
# -*- coding: utf-8 -*-
"""whole_brain.core — 模型层核心：认知矩阵等主模型架构"""
```

- [ ] **Step 2：确认目录建立**

Run: `Test-Path src\whole_brain\core\__init__.py`
Expected: `True`

- [ ] **Step 3：提交**

```bash
git add src/whole_brain/core/__init__.py
git commit -m "chore: create whole_brain/core package"
```

### Task A.2：移动 matrix 目录（git mv 保留历史）

**Files:**
- Move: `src/common/L4_1_models/matrix/` → `src/whole_brain/core/matrix/`

- [ ] **Step 1：用 git mv 整目录移动**

```bash
git mv src/common/L4_1_models/matrix src/whole_brain/core/matrix
```

- [ ] **Step 2：确认新旧位置**

Run: `Test-Path src\whole_brain\core\matrix\core.py; Test-Path src\common\L4_1_models\matrix`
Expected: `True` 然后 `False`

- [ ] **Step 3：编译扫描（此时预期出现引用断裂，仅确认移动本身无语法问题）**

Run: `$env:PYTHONPATH="src"; python scripts\_verify_migration.py whole_brain.core.matrix.core`
Expected: `编译: 2948 文件, 0 错误`（编译不解析跨模块 import，故仍 0）；`导入: ... FAIL whole_brain.core.matrix.core -> ...` 可能因内部相对引用而失败，下一步修复

- [ ] **Step 4：先不提交，进入 A.3 修内部引用后一起提交**

### Task A.3：修复 matrix 内部的自引用（如有绝对路径 import）

**Files:**
- Modify: `src/whole_brain/core/matrix/*.py`（core.py / initialization.py / orchestrator.py / variants/*.py 中出现 `common.L4_1_models.matrix` 的自引用）

- [ ] **Step 1：扫描 matrix 内部自引用**

Run: `$env:PYTHONPATH="src"; python -c "import subprocess" ; Select-String -Path src\whole_brain\core\matrix\*.py,src\whole_brain\core\matrix\**\*.py -Pattern 'common\.L4_1_models\.matrix'`
Expected: 列出所有自引用行（可能为 0 行，若全用相对 import 则无需改）

- [ ] **Step 2：将自引用改为新路径**

把匹配到的 `common.L4_1_models.matrix` 全部替换为 `whole_brain.core.matrix`（仅限 matrix 目录内文件）。

- [ ] **Step 3：验证 matrix 可独立导入**

Run: `$env:PYTHONPATH="src"; python scripts\_verify_migration.py whole_brain.core.matrix.core whole_brain.core.matrix`
Expected: `导入: 2 OK, 0 FAIL`

### Task A.4：更新外部 4 个引用文件 + 配置

**Files:**
- Modify: `src/systems/tiandao/L5_2_services/orchestrators/system_orchestrator.py`
- Modify: `src/systems/tiandao/L4_0_engines/infra/deployment/tier.py`
- Modify: `src/systems/tiandao/L4_0_engines/modeling/__init__.py`
- Modify: `src/systems/tiandao/L4_1_models/cognitive/concept/wave/alignment.py`
- Modify: `configs/cognitive_matrix_assembly.yaml`（line 23/65/249/322）

- [ ] **Step 1：全仓替换 import 路径**

把这 4 个 .py 中的 `common.L4_1_models.matrix` 全部替换为 `whole_brain.core.matrix`。
配置中 4 处：`common.L4_1_models.matrix.core` → `whole_brain.core.matrix.core`；`common.L4_1_models.matrix.variants.multimodal` → `whole_brain.core.matrix.variants.multimodal`。

- [ ] **Step 2：确认全仓无残留旧路径**

Run: `Select-String -Path src\**\*.py,configs\*.yaml -Pattern 'common\.L4_1_models\.matrix' | Select-Object -First 5`
Expected: 无输出（0 残留）

- [ ] **Step 3：编译 + 关键导入验证**

Run: `$env:PYTHONPATH="src"; python scripts\_verify_migration.py whole_brain.core.matrix.core systems.tiandao.L5_2_services.orchestrators.system_orchestrator`
Expected: `编译: 2948 文件, 0 错误`；`导入: 2 OK, 0 FAIL`

### Task A.5：全链路验证 + 提交

- [ ] **Step 1：跑全链路冒烟**

Run: `$env:PYTHONPATH="src"; python scripts\_test_sys_init.py 2>&1 | Select-String -Pattern "\[OK|\[FAIL|brain=|stages=|active=|Epoch"`
Expected: `[OK] core_init ... brain=69 regions=70`；`training_start` loss 下降；`tick 0: stages=11 active=7`

- [ ] **Step 2：确认认知核心仍能实例化并注入**

Run: `$env:PYTHONPATH="src"; python -c "import sys; sys.path.insert(0,'src'); from whole_brain.core.matrix.core import CognitiveMatrixCore; c=CognitiveMatrixCore(time_steps=2,entity_dim=8,relation_dim=4,state_dim=16); print('core OK', c.name)"`
Expected: `core OK CognitiveMatrixCore`

- [ ] **Step 3：提交整个 A 阶段**

```bash
git add -A
git commit -m "refactor: migrate matrix core to whole_brain/core (trinity phase A pilot)"
```

- [ ] **Step 4：回滚预案（若任一步失败）**

```bash
git reset --hard HEAD   # 回到 Phase A 之前的提交
```

---

## Phase B-E 路线图（本次不执行，沿用同方法论）

> 每个后续 Phase 都按 Phase A 的 5 步模板执行：建目标目录 → git mv → 修内部自引用 → 更新外部引用+配置 → 全链路验证+提交。每个可独立回滚。

| Phase | 迁移单元 | 现位置 → 目标 | 预估引用面 | 风险 |
|-------|---------|--------------|-----------|------|
| **B** | hilbert 意识空间 | `common/L4_1_models/hilbert/` → `whole_brain/hilbert/` | ~20 文件 | 中 |
| **C** | dream / emotion / cerebellum / sleep | `common/L4_1_models/{dream,emotion,cerebellum,sleep}/` → `whole_brain/consciousness/` 或独立子目录 | ~15 文件 | 中 |
| **D** | quantum + tiandao 侧模型架构 | `systems/tiandao/L4_1_models/cognitive/{quantum,arch,vla}` → `whole_brain/` | 大 | 高 |
| **E** | common/L4_1_models 余下"零件" 重命名 | `common/L4_1_models/` → `common/components/`（snn/neural/attention/liquid/encoders...） | 极大（全仓 import） | 极高，需专门批处理脚本 |

**Phase E 特别说明：** `common/L4_1_models → common/components` 是全仓最大改动，必须先写专用的引用重连脚本（扫描 + 精确替换 + `__init__` 惰性映射同步），并在独立分支上分子目录（先 snn，再 neural...）逐个 git mv + 验证，严禁一次性整体移动。

---

## Self-Review 检查表（编写者自查，已执行）

1. **Spec 覆盖**：用户诉求"模型单独抽出、共享层支撑、模型层组装" → Phase A 直接实现 matrix 入驻 whole_brain；Phase B-E 覆盖其余模型架构与零件层重命名。✅
2. **占位符扫描**：无 TBD/TODO；每个 code step 均含实际代码或精确命令。✅
3. **路径一致性**：`whole_brain.core.matrix` 命名在 A.2/A.3/A.4/A.5 全程一致；配置 4 处与 .py 4 文件替换目标一致。✅
4. **回滚**：每个 Phase 独立 commit，提供 `git reset --hard` 预案。✅
5. **验证闭环**：每步都有 Run + Expected；基线 `2948 文件 0 错误` 与 `brain=69 regions=70` 贯穿始终。✅
