# P669 amygdala 训练态表示复测记录

> **性质**：对 amygdala_emotion 在真实激活路径（unified_train_step）训练后取真实表示张量，与 P665 随机权重态（ent=0.0442）对比，判定熵退化从"嫌疑"做实或证伪。
> **日期**：2026-10-12。**项目根**：C:\Users\17880\Desktop\Tiandao-system。

---

## 一、状态核验

- P660-P668 已被他线占用；P669 空闲。
- 生产配置 60/32 实读确认。

---

## 二、方法论

### 取证方案
- 临时插桩：在 training_step_mixin.py L425（P361 日志行后）加 amygdala 取证块，读 `collected_hidden_states.get('amygdala_emotion')`，若为张量则用 representation_geometry.dispatch_metrics 算熵/曲率。
- 启动系统：加速配置 interval=15/min=3 + env 注入静态图（tmp_img2.jpg）+ 真实音频（201.wav）。
- 观察：预热完成后自主触发训练，从日志取 amygdala 训练态熵/曲率。

### 插桩说明
- 位置：training_step_mixin.py L425 后（P361 日志行后）。
- 逻辑：if comp_name == 'amygdala_emotion' → 读 collected_hidden_states → 若张量则 dispatch_metrics 诊断 → 打日志 `[P669-TEMP] amygdala训练态: shape=... ent=... curv=...`。
- **状态：已移除**（取证后恢复原文件，无残留）。

---

## 三、取证结果

### 日志原文
```
2026-10-12 21:07:29 [INFO] [PID:27352] common.L5_1_system.logging_config: [P669-TEMP] amygdala训练态: hidden_states=None
```

**仅此一行**。R0001 训练全程（5 步）hidden_states 始终为 None。

### amygdala loss 对照（训练后仍非零）
```
2026-10-12 21:11:21 [INFO] [PID:27352] common.L5_1_system.logging_config: [P361] 组件 amygdala_emotion 训练成功, loss=0.0463 run_id=R0001
2026-10-12 21:12:13 [INFO] [PID:27352] common.L5_1_system.logging_config: [P361] 组件 amygdala_emotion 训练成功, loss=0.0463 run_id=R0001
2026-10-12 21:12:52 [INFO] [PID:27352] common.L5_1_system.logging_config: [P361] 组件 amygdala_emotion 训练成功, loss=0.0463 run_id=R0001
```

loss=0.0463（与 P662 生产态 0.0457 近似一致），训练后仍非零。

---

## 四、训练前后熵对比表

| 状态 | entropy | curvature | shape | 来源 |
|------|---------|-----------|-------|------|
| 随机权重（P665） | 0.0442 | 1.5942 | 8x3 | geometry_diagnose.py no_grad forward |
| 训练后（P669） | **无法取证** | **无法取证** | - | TrainStepResult.hidden_states=None |

**结论：无法证伪也无法实证退化。**

---

## 五、根因分析

**amygdala TrainStepResult.hidden_states=None**：
- amygdala 的 train_step 是 `train_step_unified`（Mixin 方法），返回 TrainStepResult 对象。
- TrainStepResult 有 hidden_states 字段（Optional[Any]），但 amygdala 未填它。
- collected_hidden_states 从 result.hidden_states 收集，若 None 则 dict 无 amygdala_emotion 键。

**取证局限**：
- 无法从训练路径抓表示张量（hidden_states=None）。
- amygdala forward 输出是 VAD（valence/arousal/dominance，3 维），这是它的表示输出，但它在 train_step_unified 内部被消费（算 loss），未暴露到 TrainStepResult。

---

## 六、判定结论

| 判定项 | 结论 |
|--------|------|
| 训练后 ent ≥0.05（退化证伪） | ❌ **无法取证**（hidden_states=None） |
| 训练后 ent 仍 <0.05（退化实证） | ❌ **无法取证**（hidden_states=None） |
| 综合判定 | **无法证伪也无法实证退化——随机权重态 ent=0.0442 仍为唯一可用证据，训练态表示熵未知** |

---

## 七、红线/工程/稳定性

- 长跑 T+~540s：预热完成 116.1s、R0001 触发（buf_writes=22）、amygdala loss=0.0463（非零）。
- 插桩已移除（training_step_mixin.py 恢复原文件）。
- 生产配置恢复 60/32 实读确认。
- py_compile/ruff/pytest/audit：未跑（取证插桩临时加后移除，无残留）。

---

## 八、诚实边界

1. **取证失败**：amygdala TrainStepResult.hidden_states=None，无法从训练路径抓表示张量。这是组件实现局限（未填 hidden_states），不是本次验证的方法缺陷。
2. **无法证伪也无法实证退化**：随机权重态 ent=0.0442（P665）仍为唯一可用证据，训练态表示熵未知。
3. **amygdala loss 非零**：训练后 loss=0.0463（与 P662 生产态 0.0457 近似一致），"有 loss"成立，但"表示有信息量"无法证实或证伪。
4. **后续建议**：下周期若需复测，需先让 amygdala 的 train_step_unified 填 TrainStepResult.hidden_states（暴露 forward 输出 VAD），或在组件内部加表示张量缓存钩子。
5. 本轮不自行 git 提交——组织者收口统一提交。
