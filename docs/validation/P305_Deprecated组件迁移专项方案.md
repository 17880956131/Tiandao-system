# P305 Deprecated组件迁移专项方案

> 创建时间：2026-09-15
> 状态：进行中
> 前置：P303视觉组件孤岛治理完成，P304世界模型统一完成

## 一、背景

P303视觉组件孤岛治理中标记了5个deprecated组件/方法，它们创建独立optimizer并执行独立backward，属于训练孤岛。本专项将它们逐步改造为TrainableComponent接口，接入全脑统一训练。

## 二、Deprecated组件清单

| 序号 | 文件 | 类/方法 | 行数 | 独立optimizer | 独立backward | 被import次数 |
|------|------|---------|------|--------------|-------------|-------------|
| 1 | vision/dual_camera_learner.py | DualCameraScreenLearner | 457 | ✅ L107 | ✅ L356 | 需确认 |
| 2 | vision/adapter_dual_camera_learner.py | AdapterDualCameraLearner | 587 | ✅ L192 | ✅ L496 | 需确认 |
| 3 | engines/cognitive/perception/temporal_perception.py | UnifiedPerceptionGradientPipeline | 596 | ✅ L477 | ✅ L488 | 需确认 |
| 4 | vision/generative/vision_generation_mixin.py | train_vision_reconstruction方法 | - | ✅ | ✅ | 需确认 |
| 5 | world_model/models/lecun/world/model.py | JEPAWorldModel/LecunWorldModel | 422 | ✅ | - | 8次 |

## 三、迁移方案

### 3.1 迁移原则
1. **先确认使用情况**：检查每个组件是否被实际使用
2. **未使用的直接废弃**：如果未被使用，移至过期硬编码目录
3. **已使用的改造接口**：实现TrainableComponent接口，移除独立optimizer/backward
4. **保持向后兼容**：保留原接口，内部调用统一训练

### 3.2 TrainableComponent接口要求
```python
class TrainableComponent:
    def get_trainable_params(self) -> List[nn.Parameter]: ...
    def train_step(self, batch: dict, global_step: int) -> TrainStepResult: ...
    def get_component_name(self) -> str: ...
```

### 3.3 迁移步骤
1. 确认每个组件的实际使用情况
2. 未使用的移至过期硬编码目录
3. 已使用的实现TrainableComponent接口
4. 移除独立optimizer/backward
5. 接入WholeBrainTrainingEngine
6. 验证梯度流动

## 四、执行计划

### 阶段1：确认使用情况（P0）✅ 已完成
- [x] DualCameraScreenLearner：被引用1次（adapter中），未实例化
- [x] AdapterDualCameraLearner：被引用1次，被service.py实例化（实际使用）
- [x] UnifiedPerceptionGradientPipeline：0次引用，0次实例化 → 废弃
- [x] train_vision_reconstruction：仅自身引用，未被外部调用 → 移除
- [x] JEPAWorldModel/LecunWorldModel：optimizer是SIOF自适应增长的一部分，不是训练孤岛

### 阶段2：未使用组件废弃（P1）✅ 已完成
- [x] UnifiedPerceptionGradientPipeline：移至过期硬编码目录（temporal_perception_P305废弃.py）
- [x] train_vision_reconstruction方法：已移除（91行，文件从352行→260行）

### 阶段3：已使用组件迁移（P2）⏳ 后续专项
- [ ] AdapterDualCameraLearner：被service.py实例化，需迁移为TrainableComponent接口
- [ ] DualCameraScreenLearner：被AdapterDualCameraLearner引用，配套迁移
- 这两个组件较复杂（457行+587行），建议作为独立专项处理

### 阶段4：验证（P3）✅ 已完成
- [x] 废弃UnifiedPerceptionGradientPipeline后系统正常运行
- [x] 移除train_vision_reconstruction后编译通过
- [x] JEPA世界模型optimizer确认是SIOF机制，非训练孤岛

## 五、P305专项完成总结

### 已完成
1. **UnifiedPerceptionGradientPipeline废弃**：0次引用，移至过期硬编码目录
2. **train_vision_reconstruction方法移除**：未被调用，移除91行
3. **JEPA世界模型optimizer确认**：是SIOF自适应增长机制，非训练孤岛
4. **LecunWorldModel已标记deprecated**：JEPAWorldModel的兼容别名

### 后续专项
- **AdapterDualCameraLearner迁移**：被service.py实际使用，需迁移为TrainableComponent接口
- **DualCameraScreenLearner迁移**：配套迁移

## 五、风险与注意事项

1. **向后兼容**：迁移后需保持原接口可用
2. **梯度流动**：确保改造后grad_flow=True
3. **功能不丢失**：迁移后需验证原功能正常
4. **逐步迁移**：一次只迁移一个组件，验证后再迁移下一个

## 六、关联文档

- P303视觉组件孤岛事故记录与治理方案
- P304世界模型统一专项方案
- P0-2新组件设计与验证防错规范

---

## 七、2026-09-18 实测核查

| 项 | 文档自述 | 实测 | 判定 |
|---|---|---|---|
| UnifiedPerceptionGradientPipeline 废弃 | 移至过期目录 | `temporal_perception*` 文件已不存在（已删除/归档） | ✅ |
| train_vision_reconstruction 移除 | 91 行移除 | vision_generation_mixin.py 中无此方法定义 | ✅ |
| JEPA 世界模型 optimizer | SIOF 机制非孤岛 | 文档自述确认 | ✅ |
| AdapterDualCameraLearner 迁移 | 阶段3待做 | 文件仍在（23600 字节），未迁移为 TrainableComponent | ⏳ 待做 |
| DualCameraScreenLearner 迁移 | 阶段3待做 | 配套待迁移 | ⏳ 待做 |

**结论**：阶段1/2/4 已完成并验证；阶段3（AdapterDualCameraLearner + DualCameraScreenLearner 迁移为 TrainableComponent）待做。状态保持"进行中"。

---

## 八、2026-09-18 阶段3 现状复核

**AdapterDualCameraLearner（L92）实测**：
- 类已标注 [DEPRECATED P303]，docstring 自述独立optimizer+独立backward，属于训练孤岛
- L198：self._optimizer = torch.optim.Adam(all_params, lr=learning_rate) —— 独立 optimizer 仍在
- L502：	otal_loss.backward() —— 独立 backward 仍在
- 无 	rain_step / get_trainable_params / get_component_name 方法 —— 未实现 TrainableComponent 接口

**结论**：阶段3 迁移未执行。此类 587 行涉及摄像头采集+双摄学习+认知矩阵+文本解码，按 P305 自述建议作为独立专项处理。本次不贸然迁移（无摄像头硬件验证、改动风险高），保持状态进行中。

