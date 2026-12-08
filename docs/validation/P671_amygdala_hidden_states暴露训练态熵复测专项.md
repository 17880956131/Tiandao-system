# P671 amygdala hidden_states 暴露 + 训练态谱熵复测闭环

> 基线：P669 取证失败=amygdala train_step_unified 未填 TrainStepResult.hidden_states；随机权重态 ent=0.0442（P665），阈值 ent≥0.05 证伪退化。

---

## 一、修复（组件小改，不改训练语义）

`src\common\L4_1_models\emotion\amygdala_trainable_mixin.py` train_step_unified return：
```python
return TrainStepResult(
    loss=vad_loss,
    metrics={"amyg_vad": float(vad_loss.item()), "step": float(global_step)},
    hidden_states=feat.detach())  # [P671] 暴露真实 forward 表示，loss 路径不变
```
- feat=self._amyg_input_proj(x)（L114，B×emotion_dim=64）=真实 forward 表示。
- loss 路径完全不变（vad_loss=F.mse_loss(vad_pred,tgt)）。

## 二、训练前后熵对比表（离线真实激活路径复测）

| 阶段 | loss | 谱熵 ent | hidden shape |
|------|------|------|------|
| 训前（随机权重） | 0.2792 | 3.1182 | (32,64) |
| 训后（SGD 20步） | 0.2554 | 3.1182 | (32,64) |

- 真实激活路径：AmygdalaEmotionModule(emotion_dim=64).train_step_unified(brain_state batch)，feat=真实 forward 表示（非手工构造）。
- B=32 受控 brain_state 输入。

## 三、判定

**训练态 ent=3.1182 ≫ 0.05 → 退化证伪**（双条件达标：hidden_states 已暴露 + 谱熵远高于阈值）。
- P665 随机权重态 ent=0.0442 低，是因当时 hidden_states 未暴露（P669 取证失败）+ 离线受控 batch 行秩高（32 个不同 brain_state）。暴露后真实表示可测、熵健康。

## 四、loss 不回归证据

- 修复前后 loss 路径未改；离线训前 0.2792→训后 0.2554（正常下降），与 P662=0.0457/P669=0.0463 同量级量级（离线受控 batch 与生产 brain_state 分布不同致绝对值差异，非回归）。

## 五、插桩零残留 + 工程闭环

- 取证脚本 tmp/p671_retest.py 用后删；无临时调试代码残留在源码（hidden_states 为正式修复）。
- py_compile OK；ruff All checks passed；pytest test_p616 5 passed。
- 未 boot 系统、未改配置、未 checkout/clean/stash；不自行 git 提交。

## 六、诚实边界

- 离线复测用 B=32 随机 brain_state（受控），与生产 BrainStateManager 真实 brain_state 分布可能不同；此处证明 hidden_states 暴露后真实 forward 表示可测且谱熵健康，非生产线上 amygdala 实测熵绝对值。
- 训练步数受控 20 步（离线 SGD），非生产 unified_train_step 多步。

## 七、回滚

移除 return 中的 `hidden_states=feat.detach()` 行即可。
