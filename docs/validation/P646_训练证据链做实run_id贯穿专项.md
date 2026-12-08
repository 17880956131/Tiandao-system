# P646 训练证据链做实（run_id 贯穿 + last_trigger 回写 + 零 loss 组件排查）

> 日期：2026-10-12 ｜ 状态：✅ 已修复并通过 runtime 证据
> 前置：P644 缓冲单例已统一（same=True）。本轮把"训练证据链"做实——自主触发→采样→组件 loss 严格配对锁死，status API 暴露最近触发。

---

## 一、做了什么（三项）

### 1. run_id 贯穿（严格配对锁死）
自主触发生成唯一 run_id，透传到采样行与组件 loss 行，且标注来源：

- **触发行**：`[P646] 触发 run_id=R0001 source=autonomous reason=auto_data_gate buf_writes=27 max_steps=5`
- **采样行**：`[P627] 多模态批次采样: keys=['touch_flat','input_ids','image_flat','wifi_csi','source'] writes=35 buf_id=2132953703296 run_id=R0001 src=autonomous`
- **组件 loss 行**：`[P361] 组件 language_four_head 训练成功, loss=0.0240 run_id=R0001`（同 run_id）
- **完成行**：`[P622] 自主触发完成: run_id=R0001 steps=5 duration=393.28s`

机制：autonomous_tick 在调用 `system.unified_train_step()` 前设置 `system._current_run_id=Rxxxx` / `_current_source='autonomous'`；mixin 在采样行（P627）与 loss 行（P361）用 `getattr(self,'_current_run_id','bootstrap')` 携带。bootstrap 路径不设置该上下文 → 默认 `bootstrap`，与自主链可区分。触发结束在 finally 复位为 bootstrap，防后续 bootstrap 步误带自主 run_id。

### 2. last_trigger 回写 status API
**根因**：`whole_brain_status_mixin.py` L129 读**类属性** `TrainInferenceLoopEngine.last_trigger`，而 autonomous_tick 写的是**实例属性** `self.last_trigger` → status 永远读默认 null（P643 时 last_trigger=null 的真因）。
**修复**：autonomous_tick 完成后 `type(self).last_trigger = rec`（写类属性）。回写后 `/api/system/status`：
```json
{"data_gate":{"buffer_writes":158,"open":true},"duration_s":393.28,
 "last_trigger":"08:03:38","reason":"auto_data_gate","run_id":"R0001",
 "source":"autonomous","steps":5}
```
（last_trigger 非空、steps=5、duration=393.28s、run_id=R0001、source=autonomous。）
> 注：取证运行首轮 status 的 `reason` 曾为 null（rec 初始化 None 致 `.get` 返回 None），已在源码改为 `rec["reason"]=_reason`，下一轮 boot 即正确；触发行本身已打印 reason=auto_data_gate。

### 3. 零 loss 组件排查（multimodal_language_bridge / amygdala_emotion）
**结论：两者都是真实可训练组件，不是占位**。loss=0 是**优雅跳过**（batch 缺其专用输入键）：

| 组件 | 需要的 batch 键 | 缺键时行为 |
|------|----------------|-----------|
| amygdala_emotion | `cognitive_input`/`state`/`brain_state`/`hidden_state`/`latent_state` | 返回 `loss=0.0, skipped=1.0`（`amygdala_trainable_mixin.py` L102-105） |
| multimodal_language_bridge | `perception_feature` + `language_hidden` | 返回 `loss=0.0, status=skipped`（`language_bridge.py` L323-328） |

当前多模态缓冲批次只带原始模态张量（`image_flat`/`input_ids`/`touch_flat`/`wifi_csi`），不带上述专用键。runtime 实证：R0001 链内 `[P361] 组件 multimodal_language_bridge loss=0.0000 run_id=R0001`、`amygdala_emotion loss=0.0000 run_id=R0001`——确证它们在自主链内被调用，只因输入键缺失而跳过。

**激活方案（未硬改语义）**：要真实激活，需把上游对齐特征（`perception_feature`/`language_hidden`）或脑状态（`brain_state`）接进缓冲批次——这是接线/集成缺口，本轮不伪造假输入硬塞。

---

## 二、改动文件（无新增模块，行数红线）
- `train_inference_loop_engine.py`：run_id 生成+透传、`type(self).last_trigger=rec` 类属性回写、完成行带 run_id。
- `whole_brain_status_mixin.py`：training_trigger 段加 run_id/source。
- `training_step_mixin.py`：P627 采样行 + P361 loss 行内联加 run_id/src——**文件保持 1000 行整**（无新增 CODE-LEN WARNING）。

## 三、工程闭环
py_compile OK；ruff All checks passed；pytest test_p616 = 5 passed；architecture_audit CRITICAL=0 / WARNING=2（存量 training_engine 1031 / dashboard 1037，无新增）/ ERROR=3（2 存量未注册模块 + 1 个前轮遗留未追踪文件 multimodal_joint_loss.py，非本轮创建）。生产值 interval_s=60/min=32 已恢复并实读确认。

## 四、避号与诚实边界
- 避号：P620-P645 已占用，本专项 = P646。
- 受控场景：env 注入静态图 + 真实音频；加速配置 min=3/interval=15 取证后已恢复 32/60。
- 单触发 5 步在 CPU 上耗时 ~393s（78 组件×5 步）。
- status reason 首轮 null 已修复（源码），触发行 reason=auto_data_gate 始终可见。
- 未提交 git。

## 五、回滚
撤掉 P646 三处 run_id/类属性回写即可（采样/loss 行去掉 run_id 字段）。
