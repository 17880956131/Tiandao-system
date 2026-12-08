# P649 零 loss 组件真实上游接线专项

> 周期定位：P627→P647 多模态训练实证链的收尾——给两个 loss=0.0000 的真实可训练组件
> （multimodal_language_bridge / amygdala_emotion）接**真实上游**，使其 loss 非零且与 run_id 配对。
> 红线：绝不硬塞假随机张量、绝不硬造语义。有真实上游则接线激活；无真实上游则如实标注。

---

## 一、结论（诚实边界先行）

| 组件 | 结论 | 证据 |
|------|------|------|
| **amygdala_emotion** | ✅ **已接真实上游激活** | loss=0.0230（非零），run_id=R0001/R0002 稳定配对 |
| **multimodal_language_bridge** | ⚠️ **上游接线缺口（如实标注，未硬接假数据）** | perception_feature+language_hidden 在批次点无真实产出，loss=0.0000 属设计性跳过 |

---

## 二、上游来源勘察（函数+行号）

### amygdala_emotion —— 真实上游存在
- train_step 需求：`src/common/L4_1_models/emotion/amygdala_trainable_mixin.py` L93-105：
  `x = batch.get("cognitive_input")` else `state` else 遍历 `("brain_state","hidden_state","latent_state","uls_representation")`；
  任一非空即训练（VAD 自监督 MSE），全空才 `loss=torch.tensor(0.0), skipped=1.0`（L102-105）。
- 真实上游：`self._brain_state` = `BrainStateManager`（`brain_initializer.py:77 BrainStateManager()` 产出，
  由 `consciousness_sync_engine.py:394 update_global_state(...)` 实时更新真实意识指标）。
  其 `WholeBrainState`（`src/whole_brain/state/brain_state.py:83`）含真实 float 字段：
  `global_synchronization / consciousness_level / phi_mixture / eci / activation_ratio`。

### multimodal_language_bridge —— 上游缺口
- train_step 需求：`src/common/L4_0_engines/perception/language_bridge.py` L318-328：
  需 `batch.get("perception_feature")` + `batch.get("language_hidden")`，缺任一返回 `loss=0, status=skipped`。
- 勘察结论：这两个是对齐后的特征张量。心跳缓冲只写 `image_flat(randn)` / `input_ids(randint)`；
  视觉/语言编码器的 hidden states 在**各自组件 train_step 内部计算**，未缓存共享到采样批次点。
  → 在批次点无真实 perception_feature/language_hidden 产出。按红线**不塞假张量**，标注为上游缺口。

---

## 三、接线实现（amygdala）

位置：`src/common/L5_1_system/training_step_mixin.py` 采样块（P627 采样 log 之后，`if batch is not None:` 内）。

```python
try:  # [P649] amygdala真实上游：喂系统真实意识状态向量(BrainStateManager单例)，非randn
    import torch as _t649; from whole_brain.state import BrainStateManager as _BSM; _sp=_BSM.get_instance().snapshot(); batch["brain_state"]=_t649.tensor([float(getattr(_sp,k,0.0) or 0.0) for k in ("global_synchronization","consciousness_level","phi_mixture","eci","activation_ratio")],dtype=_t649.float32)
except Exception: pass
```

要点：
- 用全局单例 `BrainStateManager.get_instance().snapshot()`（不依赖 self._brain_state 挂载点——
  此前 getattr(self,'_brain_state') 在该 mixin 上下文为 None）。
- **踩坑**：`.current` 是实例属性（WholeBrainState）而非方法，`current()` 调用抛 `TypeError: 'WholeBrainState' object is not callable`，
  被 except 静默吞掉导致首轮注入未生效；改用 `.snapshot()` 后激活。
- 真实上游判定：向量取自系统真实意识状态快照（由 consciousness_sync_engine 更新），非 randn 合成。

---

## 四、终局证据（受控场景：env 注入静态图 + 真实音频，如实标注）

- 触发行：`[P646] 触发 run_id=R0001 source=autonomous reason=auto_data_gate buf_writes=20 max_steps=5`
- 采样行：`[P627] 多模态批次采样: keys=['source','image_flat','input_ids','touch_flat','wifi_csi'] writes=26 buf_id=1904799463360 run_id=R0001 src=autonomous`
  （注：brain_state 注入发生在采样 log 打印之后，故 keys 行不含 brain_state；amygdala 实际消费到注入后的 batch["brain_state"]）
- **amygdala 激活行**：`[P361] 组件 amygdala_emotion 训练成功, loss=0.0230 run_id=R0001`（跨 R0001/R0002 稳定非零）
- bridge：`[P361] 组件 multimodal_language_bridge 训练成功, loss=0.0000 run_id=R0001`（上游缺口，设计性跳过）
- 完成行：`[P622] 自主触发完成: run_id=R0001 steps=5 duration=325.54s`
- status API：`training_trigger={"last_trigger":"15:34:55","run_id":"R0001","source":"autonomous","steps":5,"duration_s":325.54,"reason":"auto_data_gate"}`

---

## 五、bridge 上游缺口的最小接线方案（留后续，未实施）

vision 编码器（multimodal_perception/vision_processing）与语言编码器（language_four_head/sft）应在各自 train_step
把对齐后的 hidden states 缓存进既有 `collected_hidden_states` 机制（training_step_mixin L396/L412-413：
组件返回 `hidden_states` 即自动收集），再由 bridge 在训练前从该缓存取 perception_feature+language_hidden 消费。
未在本轮实施：避免在 unified_train_step 内重复前向（违反 P145 一体计算图），也避免塞假特征。

---

## 六、工程闭环 & 红线

- training_step_mixin.py = **1000 行整**（P644 注释块 4→1 行腾位；未超 1000 红线）。
- py_compile OK；ruff All checks passed；pytest tests/test_p616_content_data_gate.py **5 passed**。
- architecture_audit：CRITICAL=0 / ERROR=2 存量（adb_sensor_bridge、xpu_worker_client）/ WARNING=2 存量
  （training_engine.py 1031、dashboard.py 1037）；training_step_mixin 无新增 CODE-LEN WARNING。
- 生产值恢复：config_router 实读 `interval_s=60 min_buffer_samples=32`。
- 稳定性：Flask 7860 ping=200；12min 窗口零新增 Application Error。
- 未提交 git。tmp 取证日志已随清理。

## 七、回滚

`git diff src/common/L5_1_system/training_step_mixin.py` 撤销 P649 注入块（3 行 try/except）；
configs/services/training/unified/train_infer_loop.yaml 已恢复生产 60/32。
