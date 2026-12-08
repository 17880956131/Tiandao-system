# P222_world_model_SIOF可增长位点专项.md

> **状态**：已完成
> **侧别**：模型侧
> **类型**：验证记录

## 一、区域定义

**区域**：world_model（世界模型区域）
**脑区规格**：`whole_brain_auto_scaling.JEPAWorldModel`（REGISTRY 9 区之一）
**职责**：JEPA 是世界模型 4 类主训练覆盖之一（P0-3/P0-4），潜空间维度增长影响预测精度与训练稳定性

## 二、可增长参数（REGISTRY tunable）

```
latent_dim / hidden_dim
```

来源：`src/common/L4_0_engines/hardware/whole_brain_auto_scaling.py` REGISTRY 定义，
SIOF 进化搜索的搜索空间（min/max/step/current）。

## 三、yaml 组件映射（P213-R3）

**映射组件**：jepa_world_model (JEPAWorldModel)

[P213-R3] 本区域在 yaml 中无同名组件注册，经 `REGION_COMPONENT_MAP` 映射到真实可训练组件。
此前 SIOF 接受本区后 `apply_growth` 全部 skipped（no_instance），映射建立后组件实例可定位。

## 四、grow 支持核查（2026-09-10）

| 能力 | 状态 |
|------|------|
| 组件实例化 | ✅ 可实例化（经 yaml 元信息） |
| grow 方法 | grow_latent_dim ✅ / grow_hidden_dim ✅ / get_param_version ✅ |
| 参数版本号 | ✅ get_param_version() 存在（grow 后自增） |

## 五、验证结果

- 映射后 `_load_component_meta('world_model')` → 组件元信息读取成功（class_path/class_name 有效）
- `apply_growth({'world_model': {...}})` → no_grow_method（优雅跳过）
- 无 grow 方法时优雅跳过（no_grow_method），不崩溃、不误改

## 六、优化实施

- [P213-R3] `growth_runtime.py`：REGION_COMPONENT_MAP + PARAM_SYNONYMS（参数名同义词归一化）+ noop 不计入 changed
- ✅ REGION_COMPONENT_MAP 映射已建立

## 七、专项实施（P222-SIOF）

- grow_latent_dim（128→256 验证通过）：基类 encoder 末层 Linear(1024→new)、基类 dynamics_predictor（输入/输出维度扩展）、JEPAEncoder(visual/embedding→new)、JEPADynamicsPredictor(embedding→new) 全重建，旧权重按左上/前列迁移，新维度零初始化，优化器重建覆盖新参数
- grow_hidden_dim（128→256 验证通过）：基类 dynamics_predictor（3 层全维度扩展）、JEPADynamicsPredictor hidden_dims=[new,new] 重建，潜空间维度不变
- 安全策略：只增不减 / 旧权重逐元素保留 / _param_version 自增 / 增长钩子可触发
- 训练闭环：grow 后 train_sensory_step 正常累积梯度（引擎统一 step）
---

关联文档：[P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md](./P213_LTC液态神经元种群n_neurons纳入SIOF可增长位点专项.md)

## 八、更新记录

- [P213-R4] grow 评估：latent_dim 贯穿 JEPAEncoder(visual/embedding) 与 JEPADynamicsPredictor(hidden_dims)，重建+权重迁移复杂
- [P222-SIOF] 专项实施完成：grow_latent_dim / grow_hidden_dim 已实现并全量验证通过（A 权重保留/B 前向形状/C 训练闭环/D noop）
