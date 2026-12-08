# P580 世界模型链注册补齐与 forward 返回 None 契约根因

> 日期：2026-10-09 ｜ 范围：世界模型（world_model）链注册/装配/消费三态核查
> 前置：P578 报告「world_model_core/pixel 未注册 + jepa 需 visual_obs + unified_world_model.forward 返回 None」
> 硬约束：P145（无独立模块/训练器/验证脚本/补丁脚本）、P363（配置化）、text-only（禁触发多模态前向，避 P560）

---

## 〇、结论速览（三态）

| 态 | 结论 | 证据 |
|----|------|------|
| 注册 | unified_world_model **已注册**（B 装配 + auto_generated auto_discovered）；A 脑区配置的 `world_model_core`→BaseWorldModel 无独立注册条目，但被 B 栈 unified/simplified 覆盖，**不重复注册** | world_model_system.yaml L117；auto_generated_components.yaml L8115；brain_regions/world_model.yaml L5-12 |
| 装配 | world_model_system 已在 serial_stages `association` 阶段（information_flow L102-110）+ 多任务模式激活；组件实际落在解剖子区 `medial_prefrontal`（category=world_model_system） | information_flow L104；dynamic.py L726/734 |
| 消费 | **已补齐**：unified_world_model 此前无 invoke 契约 → 引擎落到 forward() 兜底 → NotImplementedError 被吞成无输出（P578 所指）。补 invoke(method=predict, stage=association) 后路由到真实推理入口 | unified_pipeline_engine.py L608/L739；本专项改动 |

**判定：unified_world_model 不是设计稿/半成品**。CPU text-only 实测 `predict(latent)` 返回有限 (128,) next_state，纯 dynamics MLP，不碰 encoder/visual_obs。

---

## 一、forward 返回 None 根因（运行时证据）

### 1.1 调用路径
链执行 `unified_pipeline_engine.py`：
- 串行兜底 `_generic_invoke`（L726-744）：对每个组件 `if hasattr(inst,"forward"): result=inst.forward(t)`
- 并行单组件 `_run_one`（L582-615）：`method = invoke_cfg.get("method") or "forward"` → `getattr(inst,method)(x)`
- 两条路径在**无 invoke 契约时默认 method=forward**。

### 1.2 实测（tmp/wm_chain_probe.py，device=cpu）
```
hasattr(inst,'forward') = True
forward() 抛出 = NotImplementedError: Module [BaseWorldModel] is missing the required "forward" function
```
- `BaseWorldModel`（src/common/L3_0_base/base/world/model.py）继承 nn.Module 但**未实现 forward()**；
  它的推理入口是 `predict(state)->WorldModelPrediction`（L470）与 `predict_dynamics(latent)->tensor`（L293）。
- `UnifiedWorldModel`（src/common/L4_1_models/world_model/models/unified.py）**未覆盖 forward()**（探针 [7] 确认 `'forward' in UnifiedWorldModel.__dict__ == False`）。
- → 引擎调 forward() 抛 NotImplementedError → 被 `except Exception` 吞掉 → 组件零输出（即 P578 记录的"返回 None"）。

**根因性质：invoke 契约方法错位（forward vs predict），非逻辑 bug、非空壳。**

### 1.3 同区对照（已有工作样板）
`configs/model/cognitive/assembly/world_model_system.yaml` 中 `simplified_world_model` 早已带契约：
```yaml
invoke: {input_key: state, method: predict, output_key: world_prediction, stage: association}
```
而 `unified_world_model` / `jepa_world_model` **无 invoke 契约**（改动前 L117-134）。

---

## 二、visual_obs / P560 边界

- 触发 P560 的是 **encoder 路径**：`encode(obs)` 经 Conv2d 吃 (H,W,C) 图像；jepa 前向需 visual_obs。
- `predict()` / `predict_dynamics()` **直接在 latent 向量上跑 MLP**，不经 encoder：
  探针实测 UnifiedWorldModel.predict(随机128维) → next_state shape=(128,) finite=True；
  且 predict(torch tensor) 同样可用（np.asarray(tensor)→ndarray 通路成立）。
- **text-only 验证策略**：一律走 predict(latent)，不调 encode()/step()/train_sensory_step()，不触发 XPU 多模态前向。

---

## 三、落地改动（P363 纯配置，无代码）

仅一处：`configs/model/cognitive/assembly/world_model_system.yaml`
给 `unified_world_model` 补 invoke 契约（schema 照抄 simplified_world_model）：
```yaml
invoke:
  input_key: state
  method: predict        # 路由到真实推理入口，避开 forward() NotImplementedError
  output_key: world_prediction
  stage: association     # 世界模型是预测器，挂 association（非 output 生成层）
```

加载链确认会被消费：component_registry.py L738 `invoke=comp_cfg.get('invoke')`，
经 config_router `load_yaml_config("cognitive_matrix_assembly")` 聚合 _includes 分片（L665-673）。

---

## 四、验证记录（均 text-only / CPU）

| 探针 | 结果 |
|------|------|
| tmp/wm_chain_probe.py | BaseWorldModel 实例化 OK；get_component_name()='world_model_core'；forward() 抛 NotImplementedError；predict(latent)→(128,) finite；train_step 返回 tuple（非 TrainStepResult，loss 有 grad_fn） |
| tmp/wm_predict_probe.py | UnifiedWorldModel.predict(CPU)→(128,) finite；SimplifiedWorldModel.predict→(128,) finite；predict(tensor)→finite |
| tmp/wm_invoke_verify.py | config_router 聚合后 unified_world_model.invoke={method:predict,stage:association}；list_invoke_by_stage("association")=[simplified_world_model, unified_world_model]；jepa_world_model.invoke=None |
| scripts/architecture_audit.py | CRITICAL 0 / ERROR 0 / WARNING 2（均存量/并行任务，本改动零新增） |

---

## 五、刻意不做（边界声明）

1. **未加 core_regions 恒激活**：world_model_system 已是 baseline + 多任务模式 primary/secondary
   （reasoning_planning/rest_default/visual_understanding/sleep）。强制入 core 恒激活会改变其
   激活姿态、增加每 tick 算力，且可能连带激活需视觉的解剖子组件 → P560 风险。属更大架构决策，不硬凑。
2. **未挂 output 阶段**：世界模型是"状态→下一状态"预测器，自然位置是 association（喂 decision/metacognition）；
   output 阶段是 language/motor 生成层。硬挂 output 是架构错位。
3. **未给 jepa_world_model 补契约**：其前向需 visual_obs → P560，且属并行视觉/感知链路边界，不碰。
4. **未注册/复活 A 栈 world_model_core 与 pixel_world_model_component**：
   - world_model_core(BaseWorldModel) 已被 B 栈 unified/simplified 继承复用，重复注册即 P371/P326 查重违规；
   - pixel_world_model_component 在 auto_generated 中 status=deprecated，不复活。
5. **train_step 接口**：BaseWorldModel.train_step 返回 (loss, metrics) tuple 而非 TrainStepResult（P0-2 偏差），
   另有 train_step_standard 返回正确 TrainStepResult。本次只补推理消费链，不改训练接口（跨出本专项）。

---

## 六、改动文件清单（绝对路径）

- `C:\Users\17880\Desktop\Tiandao-system\configs\model\cognitive\assembly\world_model_system.yaml`（+13 行：invoke 契约+注释）
- `C:\Users\17880\Desktop\Tiandao-system\docs\validation\P580_世界模型链注册补齐与forward契约根因.md`（本文档）

> tmp/ 探针脚本（wm_chain_probe / wm_predict_probe / wm_invoke_verify 及 *_out.txt）为一次性验证产物，可清理。
