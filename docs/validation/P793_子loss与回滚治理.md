# P793 recon_system 子 loss 日志增强 + WeightSafety 基线治理

> 生成日期：2026-10-19
> 作者/生成模型：本线 AI 代理（豆包）
> 上游：P792 两个待办（① recon_system 子 loss 未输出 ② WeightSafety 基线偏紧嫌疑）
> 编号冲突记录：实查 `docs/validation/_P系列专项文档统一索引.md` P793 零命中（最高 P792），按 P 编号闸门采用。

---

## 一、背景（P792 两个待办）

P792 坐实 whole_brain_ae 生产真跑（loss=0.0946，grads=18/18），但留两个尾巴：

1. **recon_system 子 loss 未输出**：AE train_step 返回 metrics dict 含 recon_system/vision/text/matrix，但日志层 [P361] 只 emit 聚合 loss=0.0946，子 loss 值不可观测。
2. **WeightSafety 基线偏紧嫌疑**：step=1 于 23:22:43 开始，23:29:46 被回滚 1 次（P792 记录）——基线=0.0279 非零（P790 修复②生效），但阈值偏紧嫌疑：正常训练波动被误判退化，step 连续性被打断。

---

## 二、任务一：recon_system 子 loss 日志增强

### 2.1 实查证据链（决定性，非猜测）

**① whole_brain_ae.train_step 返回结构**（`src/common/L4_1_models/integrations/whole_brain_ae.py:264-283`）：

```python
_out, zs, mse = self.forward(feed)
loss = None
metrics: Dict[str, float] = {}
for name, m in mse.items():          # mse 含 vision/text/matrix/system
    w = self.loss_w.get(name, 1.0)
    loss = m * w if loss is None else loss + m * w
    metrics[f"recon_{name}"] = float(m.item())   # ← recon_vision/text/matrix/system 已在此写入
metrics["recon_total"] = float(loss.item())
for name, z in zs.items():
    metrics[f"z_{name}_dim"] = float(z.shape[-1])
return TrainStepResult(loss=loss, metrics=metrics)
```

**② train_component_step 返回**（`whole_brain_component_mixin.py:735-739`）：

```python
return {"loss": total_loss.item(), "metrics": result.metrics, "component": component_name}
```

metrics dict（含全部 recon_*）原样透传。

**③ 日志 emit 处**（`training_step_mixin.py:1142`，本线改动前行号）：

```python
self._logger.info("[P361] 组件 %s 训练成功, loss=%.4f run_id=%s%s", comp_name, loss_val, ...)
```

**结论（决定性）**：子 loss **已在 metrics**（whole_brain_ae.py:272），train_component_step 透传（:737），但 [P361] 日志行只打聚合 `loss_val`——**纯日志增强，非子 loss 未计算**。与 P783 头探针产出一致，无差异。

### 2.2 增强

`training_step_mixin.py` 在 [P361] 行后新增 [P793] 日志块：从 result.metrics 提取所有 `recon_*` 数值项（finite 非 nan/inf），补打一行。不硬编码组件名——任何暴露 recon_* 的组件均受益。独立 try/except 降级，日志失败不影响训练。

```python
_m793 = result.get("metrics") if isinstance(result, dict) else getattr(result, "metrics", None)
if isinstance(_m793, dict):
    _recon_items = [(k, float(v)) for k, v in _m793.items()
                    if k.startswith("recon_") and isinstance(v, (int, float))
                    and math.isfinite(float(v))]
    if _recon_items:
        self._logger.info("[P793] 组件 %s 子loss: %s run_id=%s", comp_name,
                          " ".join(f"{k}={v:.4f}" for k,v in sorted(_recon_items)), ...)
```

### 2.3 实证（探针 tmp/p793_probe.py）

whole_brain_ae 实例化 + train_step（喂 system_z(4,8)）返回 metrics：

```
recon_matrix = 1.4226
recon_system = 1.6496   ← 第4模态子 loss 有限正
recon_text   = 1.3453
recon_total  = 4.7789
recon_vision = 1.5161
z_system_dim = 128.0
```

断言全过：recon_vision/text/matrix/system/total 均在 metrics、有限正、非 nan/inf。**生产待下次 boot 核验** [P793] 日志行实际 emit（PID 57972 加载修复前代码，不杀不强占）。

---

## 三、任务二：WeightSafety 基线偏紧治理

### 3.1 实查证据链（WeightSafety_57972.log 铁证——比 P792 记录更严重）

P792 记录"回滚 1 次"。实查 `logs/modules/WeightSafety_57972.log` 全文——**实际回滚 7 次**（23:29~00:48）：

```
21:01:47  快照已保存 (step=0)              ← 基线被首个 tick 钉死在 0.0279
21:08:09  Loss 退化: 0.6120 > 基线 0.0279×1.50 (1/3)
21:49:01  Loss 退化: 0.8016 > 基线 0.0279×1.50 (1/3)
...
23:09:54  Loss 退化: 1.9074 > 基线 0.0279×1.50 (1/3)
23:14:48  Loss 退化: 0.0700 > 基线 0.0279×1.50 (2/3)
23:29:11  Loss 退化: 0.0592 > 基线 0.0279×1.50 (3/3)
23:29:46  已回滚到 step=0 (回滚次数: 1)
23:31:34~23:34:12  回滚次数: 2
23:53:20~23:57:36  回滚次数: 3  (含 65.8925)
00:07:14~00:08:53  回滚次数: 4
00:16:12~00:17:45  回滚次数: 5
00:25:32~00:33:22  回滚次数: 6
00:33:59~00:48:57  回滚次数: 7
```

**根因（数据支撑，非主观嫌疑）**：

1. 基线=0.0279 是**首个 tick 的单一样本**（某个小 loss 组件），此后再未更新（step 永远停在 0/1，periodic snapshot 永不触发）。
2. 生产调用路径 `training_step_mixin.py:1121`（改动前）以默认 `check_weight_safety=True` 调 `train_component_step` → 每个组件步后都用**该组件自己的 loss** 喂同一个全局基线。
3. 76 个组件 loss 量纲差异巨大：0.05 / 0.3 / 0.6 / 1.9 / 12.2 / **65.9**。相对钉死的 0.0279×1.5=0.04185，**几乎所有组件都"超标"**。
4. 小 loss 组件 tick 时 bad_count 衰减（else 分支 -1），连续 3 个"高 loss"组件 tick 时 bad_count 累到 3 → 回滚。
5. 这正是 `whole_brain_component_mixin.py:540-542` 注释早已警示的结构问题："避免各组件 loss 量纲不同互相误判（首个组件建基线后，其他组件 loss 全被判退化→频繁回滚）"——生产循环用默认 check_weight_safety=True 绕过了该设计意图。

**判据 1.5× 本身合理，缺陷在两处**：① 基线钉死单一样本；② 跨组件逐 tick 喂异度量 loss。

### 3.2 治理（P363 配置化 + 进既有机制，零独立训练器/优化器）

**修复 A——调用点改步级聚合**（`training_step_mixin.py`）：

- 组件循环内 `train_component_step(..., check_weight_safety=False)`——禁用 per-component tick。
- 循环末用本步各组件 loss 的算术平均统一触发一次 `engine.weight_safety_tick(step_avg_loss)`。
- 信号从"76 个异度量逐 tick"变为"1 个步级稳定平均"，跨组件量纲被平均平滑。

**修复 B——EMA 基线 + warmup**（`weight_safety_mixin.py`）：

- 基线从"钉死首样本"改为"近期 loss 指数滑动平均"（`baseline_ema_alpha=0.1`），正常 tick 时基线自适应跟踪近期 loss 水平。
- warmup（`warmup_ticks=3`）：基线建立/回滚后前 N tick 只积累 EMA 不判退化，让基线收敛到 loss 自然量级。
- 回滚后重新 warmup——消除"回滚→基线钉死→立即再误判"死循环。
- 真退化检测保留：步级平均持续 > EMA×1.5、连续 max_bad=3 步 → 仍回滚。判据未削弱。

**配置项**（`unified_training.yaml: weight_safety`，config_router 加载）：

```yaml
weight_safety:
  baseline_ema_alpha: 0.1   # EMA 跟踪系数
  warmup_ticks: 3           # 基线/回滚后宽容 tick 数
```

### 3.3 实证（探针 tmp/p793_probe.py）

| 场景 | 结果 | 期望 | 判定 |
|------|------|------|------|
| ① 正常 step 连续（步级平均 0.28~0.35，15 步） | 回滚 0 次，EMA 收敛 0.305 | 0 | ✅ step 连续性不被打断 |
| ② 单次瞬时尖峰（1.20 后立即恢复 0.30） | 动作 none | 不回滚 | ✅ 瞬时尖峰容忍 |
| ③ 持续真退化（步级平均 1.50 vs EMA~0.30，~5× 持续 5 步） | 回滚 1 次 | ≥1 | ✅ 真退化仍回滚，判据未削弱 |
| ④ 回滚后恢复正常 loss 8 步 | 再回滚 0 次 | 0 | ✅ 无回滚死循环 |

---

## 四、任务三：不回归 + 全链路

- **pytest test_matrix_consumers**：7 passed（10.43s）。基线一致。
- **架构审查**（`scripts/architecture_audit.py`）：ERROR 2（adb_sensor_bridge + xpu_worker_client——他线基线）+ WARNING 7（全 CODE-LEN 存量，training_step_mixin 1778 行本就在列仅 +37 行）。**零新增 ERROR/WARNING 类别**。
- **py_compile**：weight_safety_mixin.py / training_step_mixin.py 均 PASS。
- 四键 real/backward：现有生产复核（P792 已坐实 step=0 全 real + grads>0），本线不改喂数/backward 路径。

---

## 五、诚实边界（用户原则）

1. **子 loss 已在 metrics，纯日志增强**（非未计算）——如实。探针坐实 recon_system=1.65 有限正；生产 [P793] 日志行 emit **待下次 boot 核验**（PID 57972 加载修复前代码，不杀不强占）。
2. **基线偏紧从"嫌疑"升级为"实查坐实"**：WeightSafety_57972.log 实查 7 次回滚（P792 记 1 次为窗口内观察值），根因=基线钉死首样本 + 跨组件逐 tick 异度量。判据 1.5× 未削弱，只改基线跟踪方式与调用聚合点。
3. **探针态达标，生产待 boot 核验**——不假装生产坐实。修复已落盘，下次 boot 加载后观察 [P793] 子 loss 行 + step 0→1→2+ 连续推进零回滚 + 真退化仍回滚。
4. **step 连续性受环境限制**：76 组件单轮遍历 1.5-2min×76 ≈ 2-3h（CPU/light 模式算力约束）。本线修复范围=消除误判回滚对 step 的打断；遍历速度是环境约束，如实区分。
5. PID 57972 存活持锁（19:27:35 启动），不杀不强占。

---

## 六、改动文件清单

| 文件 | 改动 |
|------|------|
| `src/common/L5_1_system/training_step_mixin.py` | +import math；[P361] 行后补 [P793] recon_* 子 loss 日志块；组件循环内 check_weight_safety=False；循环末步级聚合 weight_safety_tick |
| `src/common/L4_0_engines/training/whole_brain/weight_safety_mixin.py` | _init_weight_safety 读 baseline_ema_alpha/warmup_ticks；weight_safety_tick 加 warmup 阶段 + EMA 基线跟踪 + 回滚后重新 warmup |
| `configs/services/training/unified/unified_training.yaml` | weight_safety 段 +baseline_ema_alpha:0.1 +warmup_ticks:3（P363 配置化） |
| `tmp/p793_probe.py` | 探针（完成后清理） |
