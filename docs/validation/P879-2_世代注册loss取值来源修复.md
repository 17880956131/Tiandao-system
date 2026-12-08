# P879-2 世代注册 loss 取值来源修复（读本 tick 实际 total_loss，废止历史 best_loss 冻结）

> 生成日期：2026-10-23 | 作者：天道系统 AI 治理线（AI 代理执行；生成模型版本不可见，不编造模型名） | 工具来源：本地代码/主日志 logs/tiandao.log/weight_registry.yaml 只读实查
> 关联：P875-8（训练产物进世代链合并）、P876（两套权重机制并行事故）、P680（世代=基座+delta 真源）、P874（编排器真训练产线）
> 范围：低风险语义修复——只改世代注册时的 loss 取值来源；不动 loss 计算、不动落盘、不动世代链结构。

## 一、根因：为什么世代 loss 会冻结

### 1.1 实锤（运行实例 PID 86168，logs/tiandao.log）

| 落盘 tick | 本 tick 实际 total_loss（tick 日志） | 注册世代写入的 loss（WeightRegistry 日志） |
|---|---|---|
| step 320（L12198/L12201） | **18.23** | **17.6277**（历史最小，冻结） |
| step 340（L13445/L13448） | **18.94** | **17.6277**（历史最小，冻结） |

YAML 侧同证（configs/common/weights/weight_registry.yaml，只读）：orchestrator_unified.generations 中 step_300/320/340 三条 loss 全部 = 17.62767219543457，不随 tick 波动。

### 1.2 机制链（为什么读出来恒等）

1. **编排器返回两个不同语义的损失**：`UnifiedTrainingOrchestrator.train_step()`（orchestrator.py L745-754）返回 dict 同时带：
   - `total_loss = ctx["current_loss"]` —— **本 tick 实际损失**；
   - `best_loss = self._best_loss` —— **历史全局最小损失**，且 orchestrator.py L742-743 仅在 `current_loss < self._best_loss` 时才更新 → **单调非升，命中一次全局最小后只降不升、长期冻结**。
2. **协调器算出了本 tick total 却没往下传**：`_train_via_orchestrator`（mixin L228）`total = float(result.get("total_loss", 0.0))` 拿到了本 tick 值，但调用 `_maybe_save_checkpoint(orch)` 时**没有把 total 传进去**。
3. **注册环节错读历史最优**：`_register_orchestrator_generation` 原实现 `_loss = float(getattr(orch, "_best_loss", 0.0) or 0.0)` —— 登记的是 `orch._best_loss`（历史最小），不是本 tick total_loss。
4. **结果**：一旦训练早期踩到全局最小 17.6277，此后每个落盘 tick（哪怕真实 loss 18.94、18.23）注册世代都复用同一个 `_best_loss` → g 系列 loss 全部冻结在历史最小值。语义错误：**best_loss 是"选最佳权重"的游标，不是"该代本次训练损失"**，世代记录 loss 应反映本次落盘 tick 的实际 total_loss。

### 1.3 调用链（修复前）

```
orch.train_step() → result{total_loss=本tick, best_loss=历史最小}
  → _train_via_orchestrator: total = result["total_loss"]   ← 本 tick 值在此
  → _maybe_save_checkpoint(orch)                           ← total 未透传
      → _register_orchestrator_generation(orch, step)
          → _loss = orch._best_loss                         ← 错读历史最小（冻结点）
          → WeightRegistry.push_generation(loss=_loss)
```

## 二、实施 diff（仅 1 个 .py 文件）

文件：`src/systems/whole_brain_system/L5_1_system/serve_train_coordinator_orchestrator_mixin.py`

### 2.1 调用点透传本 tick total（原 L212 → 现 L228-230）

```python
# ── 修改前 ──
total = float(result.get("total_loss", 0.0))
self._maybe_save_checkpoint(orch)

# ── 修改后 ──
total = float(result.get("total_loss", 0.0))
# [P879-2] 把本 tick 实际 total_loss 透传给落盘/世代注册，禁止回读历史 best_loss
self._maybe_save_checkpoint(orch, current_loss=total)
```

### 2.2 `_maybe_save_checkpoint` 签名加参并转发（原 L83 → 现 L83、L111-112）

```python
# ── 修改前 ──
def _maybe_save_checkpoint(self, orch) -> None:
    ...
    self._register_orchestrator_generation(orch, step)

# ── 修改后 ──
def _maybe_save_checkpoint(self, orch, current_loss: float = None) -> None:
    ...
    self._register_orchestrator_generation(
        orch, step, current_loss=current_loss)
```

### 2.3 注册函数改取 current_loss（原 L135 → 现 L117-118、L146-152）

```python
# ── 修改前 ──
def _register_orchestrator_generation(self, orch, step: int) -> None:
    ...
    _loss = float(getattr(orch, "_best_loss", 0.0) or 0.0)

# ── 修改后 ──
def _register_orchestrator_generation(self, orch, step: int,
                                      current_loss: float = None) -> None:
    ...
    # [P879-2] 世代 loss = 本 tick 实际 total_loss；缺参防御才回退历史 best_loss
    # （唯一调用方始终透传，回退分支不应到达；到达即告警，避免冻结语义静默回潮）
    if current_loss is None:
        _loss = float(getattr(orch, "_best_loss", 0.0) or 0.0)
        logger.warning("P879-2: 世代注册缺本 tick current_loss，回退历史 best_loss=%s", _loss)
    else:
        _loss = float(current_loss)
```

**未改动**：`push_generation` 的 alpha/mode/direction_cosine/delta_norm/淘汰逻辑；checkpoint 落盘内容；loss 计算（train_step 内部）；世代编号逻辑。

## 三、验证方式与结果

### 3.1 py_compile（P145 语法闸）

- `serve_train_coordinator_orchestrator_mixin.py` → PY_COMPILE_OK。
- 探针 `tmp/P879_2_gen_loss_probe.py`（P297 临时只读，不提交）→ py_compile 通过。

### 3.2 只读探针（tmp/P879_2_gen_loss_probe.py，零重依赖、不写磁盘 yaml）

预注入打桩 WeightRegistry（捕获 push_generation 参数、`_persist_config` 空操作，**绝不触碰在途修改的 weight_registry.yaml**），从文件路径加载 mixin 执行：

| 用例 | 输入 | 断言 | 结果 |
|---|---|---|---|
| A（实锤 step340） | current_loss=18.94，orch._best_loss=17.6277 | 注册 loss==18.94 且 !=17.6277，model_key=orchestrator_unified，file=step_340.pt | PASS |
| B（实锤 step320） | current_loss=18.23 | 注册 loss==18.23 | PASS |
| C（防御分支） | 不传 current_loss | 回退 best_loss=17.6277 并打 WARNING（生产不可达） | PASS |
| 静态链 | 源码文本断言 | `total → _maybe_save_checkpoint(current_loss=total) → 转发 current_loss → _loss=float(current_loss)` | PASS |

运行输出：`CASE_A OK: 注册 loss = 18.94` / `CASE_B OK: 注册 loss = 18.23` / `CASE_C OK` / `STATIC OK` / `ALL PROBE PASS`。

### 3.3 架构审查（scripts/architecture_audit.py）

基线 2126 问题（存量）：ERROR 4 / WARNING 11 全部落在其他既有文件（audio_worker_client、generic.py、unified_audio_engine 等），**本文件零新增 WARNING/ERROR**（mixin 约 245 行，无超长问题）。

### 3.4 下实例启动后应看到的日志证据（当前 PID 86168 不动，修复下实例生效）

1. 每个落盘 tick（每 20 步）两行日志应**数值一致**（日志 loss 两位截断，注册 loss 全精度）：
   - `WeightRegistry: 记录新世代: orchestrator_unified gN (phase=orchestrator_real, loss=X.XXXX)`
   - `ServeTrainCoordinator: tick 训练步完成 loss=Y.YY (累计训练步=N, mode=orchestrator_real)`
   - **X 对应 Y（18.x 波动），不再恒等于 17.6277/17.62767**。
2. `训练产物注册世代 gN（model_key=orchestrator_unified, 引用 weights\orchestrator\step_N.pt）——P875-8 世代链合并` 正常出现。
3. weight_registry.yaml 中 orchestrator_unified 最新世代记录的 loss 随 tick 上下波动（与 tick 日志同值），而非多条并列同一最小值。
4. **异常信号**：若出现 `P879-2: 世代注册缺本 tick current_loss，回退历史 best_loss=` WARNING，说明出现了未透传的新调用方，需按同法补传 current_loss。

## 四、遗留边界（本线不处理）

1. **未触碰** `configs/common/weights/weight_registry.yaml`（其他线在途修改，禁止提交）；探针 `_persist_config` 打桩空操作，运行期真实写回逻辑保持原样。
2. **未改世代编号**：YAML 现网多条 `generation: 6` 并列（push_generation 内 `new_gen_num=len(gens)+1` 与淘汰交互的编号问题）属另一语义，本线不动。
3. **未改训练语义**：loss 计算、optimizer.step、checkpoint state_dict/optimizer/scheduler 落盘、世代链结构（alpha/mode/delta_norm/max_generations 淘汰）一律未动。
4. **运行实例 PID 86168**（端口 5050）未 kill/重启/挂钩子；本修复随下实例启动生效。
5. 探针 `tmp/P879_2_gen_loss_probe.py` 为 P297 验证阶段临时物，不提交、不回流全脑模型。
